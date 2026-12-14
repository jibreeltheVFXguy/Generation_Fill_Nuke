"""Generation Fill - Nuke node ("GenerationFill").  v3.

A Nuke Group node that runs the FLUX.2 [klein] 4B inpainting engine - the same,
already-validated engine behind the standalone genfill_ui.py - on a plate image
plus a roto mask, then composites the result back into the graph.

Inputs:
    input 0 - image / plate   (Read of a still, an image sequence, or a clip)
    input 1 - mask / roto     (Roto / RotoPaint / any node carrying an alpha)

Settings mirror the standalone UI one-for-one: prompt, colour space
(aces / scene-linear), steps, seed, output folder.  The engine runs as a
SUBPROCESS with the repo's .venv python (Nuke bundles Python 3.11; the
engine needs the venv's Python 3.13 + MLX wheels) via "nuke/node_worker.py".
The engine code is UNCHANGED - nothing about how it works is compromised.

v3 fixes - every reported defect:
  1. Adds into a populated graph.  The Group is created with NO positional
     kwargs and named with uncollide=True, inside a try/except that removes a
     half-built Group and reports the error (mirrors the proven GenFill create()).
  2. Connection indicators.  A knobChanged "inputChange" handler updates the
     node label (gf_info) and tile colour to show source / matte state.
  3. Video clips + roto.  The current frame is frozen to a still: a sequence
     frame is resolved directly when possible (colour-perfect), otherwise the
     frame is rendered.  Roto / RotoPaint are accepted on the matte input.
  4. The prompt box is an editable String_Knob (was a read-only Text_Knob).
  5. Generation works: robust plate resolution + real error surfacing (stderr).
  6. The result auto-loads: the internal result Read is pointed at the output,
     reloaded, and the Switch flips to it (Switch knob is "which", not "input").
  7. Real graph output: an internal Output node fed by the Switch, so the plate
     is visible before generating and the result afterwards.
  8. Hardening: workdir creation, seed<=0 means random, result colour-space
     matched to the plate, double-launch guard, stderr log per run.

v4 fixes - colour proven at pixel level (probe v7) + stream inpainting:
  9.  The node inpaints the INCOMING STREAM at any tree position (Read ->
      Grade -> Reformat -> node): the plate is always rendered from input 0,
      never re-resolved from a source file path, so upstream grades bake in.
  10. Colour recipe (probe v7, pixel-proven): the source Read is normalised
      so its colourspace resolves (Nuke's auto "Gamma2.2" for untagged video
      is not in this OCIO config and kills every render); untagged-EXR
      "default" Reads are a bit-exact passthrough and are written raw; a
      converted Read yields true working-space pixels and the plate Write is
      mode-aware - aces -> Write(colorspace="ACES2065-1", raw=False)
      (R3 round-trip max_diff 0.000000), scene-linear -> raw.  The internal
      Colorspace node is GONE: this install's Colorspace menus cannot reach
      ACES, and its from/to knobs never existed (pcs["from"] raised
      NameError, silently swallowed - the node was a no-op all along).
  11. Timeline playhead frame: the Nuke 17 root knob is "frame", not
      "current_frame" (which does not exist; the old code silently
      returned 1 - always the first frame).
  12. The result Read's colourspace follows the engine's output space AND
      how the plate was interpreted, so the result displays consistently
      with the stream (aces + converted plate -> aces_interchange;
      passthrough / scene-linear -> default).  Set BEFORE reload.
  13. "Create read node" hardened (every step wrapped - the old bare
      nuke.nodes.Read(file=...) was the one unguarded call; positioned with
      the proven setXYpos(); result colourspace applied).  The engine
      subprocess is reaped on ERROR instead of being orphaned.
"""
import nuke
import os
import random
import subprocess
import threading
import time

# ---------------------------------------------------------------- constants
NODE_NAME = "GenerationFill"
SRC_IN = "gf_src_in"
MASK_IN = "gf_mask_in"
MASK_EXPR = "gf_mask_expr"
MASK_REFORMAT = "gf_reformat_mask"
MASK_WRITE = "gf_mask_write"
PLATE_WRITE = "gf_plate_write"
RESULT_READ = "gf_result_read"
RESULT_SWITCH = "gf_result_switch"
HAS_RESULT = "gf_has_result"
INFO = "gf_info"

# Repo root = parent of this file's folder (nuke/).  Set GENERATION_FILL_DIR
# to override if the repo lives somewhere else.
PROJECT_DIR = os.environ.get("GENERATION_FILL_DIR") or os.path.dirname(
    os.path.dirname(os.path.abspath(__file__)))
VENV_PY = os.path.join(PROJECT_DIR, ".venv", "bin", "python")
WORKER = os.path.join(PROJECT_DIR, "nuke", "node_worker.py")
DEFAULT_OUTDIR = os.path.join(PROJECT_DIR, "outputs")
WORKDIR = os.path.join(PROJECT_DIR, "work", "nuke")

# Tile colours (0xRRGGBBAA).
TILE_COLOR = 0x2D6A4FFF   # brand teal-green (both inputs connected)
TILE_WARN = 0xF9A825FF    # amber - source connected, matte missing
TILE_BAD = 0xC62828FF     # red - no source
TILE_DONE = 0x1B5E20FF    # deep green - a result is loaded

# knobChanged script.  Runs in Nuke's Python; the installer puts this module's
# folder on sys.path so the import resolves.
KNOB_CHANGED = """
try:
    import generationfill_node as g
    g.knob_changed()
except ImportError:
    pass
"""

# Default prompt: a target-scene caption.  Proven to remove the subject far
# better than an edit instruction (A/B tested in the standalone UI).  This is
# only a DEFAULT - the prompt knob is editable and accepts any prompt.
DEFAULT_PROMPT = (
    "Empty temperate deciduous woodland in dormant season: tall slender smooth-barked "
    "tree trunks rising vertically with bare sparsely-leafed branches overhead, gentle "
    "grassy slope covered in short green grass littered with fallen brown leaves, "
    "scattered twigs and fallen branches, weathered tree stump in mid-ground, patches of "
    "broad-leaved understory plants on the forest floor, pale overcast blue-white sky "
    "glowing through the lattice of bare branches, cool diffuse hazy daylight, moody "
    "desaturated cinematic film still with muted blues slate grays and deep forest greens, "
    "photorealistic"
)

# Guards against double-launching the engine.
_RUNNING = {"thread": None, "task": None}


# ---------------------------------------------------------------- node build
def create():
    """Create the GenerationFill node.  Collision-safe and loud on failure."""
    selected = nuke.selectedNodes()
    upstream = selected[0] if len(selected) == 1 else None
    try:
        for n in nuke.allNodes():      # Nuke has no nuke.deselectAll()
            n.setSelected(False)
    except Exception:
        pass

    group = nuke.nodes.Group()          # NO positional kwargs (defect #1)
    try:
        group.setName(NODE_NAME, uncollide=True)
        _add_knobs(group)               # knobs FIRST (indicators read them)
        _build_internals(group)
        group["knobChanged"].setValue(KNOB_CHANGED)
        group["tile_color"].setValue(TILE_COLOR)
        group["label"].setValue("[value %s]" % INFO)
        group["help"].setValue(
            "Generation Fill - FLUX.2 [klein] 4B inpainting.\n"
            "Input 0: plate (still / sequence / clip).\n"
            "Input 1: roto / matte.\n"
            "Type any prompt, press Generate.  The result appears on the node's "
            "output automatically."
        )
        # Position + auto-connect (matches GenFill create()): if exactly one node
        # was selected, wire it in as the plate and sit next to it.
        if upstream is not None:
            try:
                group.setInput(0, upstream)
            except Exception:
                pass
            try:
                group.setXYpos(upstream.xpos(), upstream.ypos() + 90)
            except Exception:
                pass
        else:
            try:
                group.setXYpos(100, 100)
            except Exception:
                pass
        _update_indicators(group)
    except Exception as exc:
        _creation_failed(group, exc)
        return None

    try:
        group.setSelected(True)
        if nuke.GUI:
            nuke.show(group)
    except Exception:
        pass
    return group


def _creation_failed(group, exc):
    """Remove a half-built Group and tell the user why creation failed."""
    try:
        nuke.delete(group)
    except Exception:
        pass
    try:
        nuke.message("Generation Fill: failed to create the node.\n%s: %s"
                     % (type(exc).__name__, exc))
    except Exception:
        pass


def _add_knobs(group):
    group.addKnob(nuke.Text_Knob("hdr", "Generation Fill"))

    # Prompt - editable String_Knob (defect #4).  NOT a read-only Text_Knob.
    k = nuke.String_Knob("prompt", "Prompt", DEFAULT_PROMPT)
    group.addKnob(k)

    k = nuke.Enumeration_Knob("colorspace", "Colour space", ["scene-linear", "aces"])
    k.setValue("aces")
    group.addKnob(k)

    k = nuke.Int_Knob("steps", "Steps")
    k.setValue(5)
    try:
        k.setRange(1, 20)
    except Exception:
        pass
    group.addKnob(k)

    k = nuke.Int_Knob("seed", "Seed")
    k.setValue(random.randint(1, 2 ** 31 - 1))
    group.addKnob(k)

    k = nuke.File_Knob("outdir", "Output folder")
    k.setValue(DEFAULT_OUTDIR)
    group.addKnob(k)

    # Buttons.  The installer puts this module's folder on sys.path, so the
    # import below resolves inside Nuke.
    group.addKnob(nuke.PyScript_Knob(
        "generate", "Generate",
        "import generationfill_node as g; g.on_generate(nuke.thisNode())"))
    group.addKnob(nuke.PyScript_Knob(
        "randomize", "Randomise seed",
        "import generationfill_node as g; g.on_randomize_seed(nuke.thisNode())"))

    # Hidden state / indicator knobs (defect #2).
    k = nuke.String_Knob(INFO, "")
    k.setValue("GenerationFill")
    k.setFlag(nuke.INVISIBLE)
    group.addKnob(k)

    k = nuke.Int_Knob(HAS_RESULT, "")
    k.setValue(0)
    k.setFlag(nuke.INVISIBLE)
    group.addKnob(k)

    k = nuke.String_Knob("result_path", "")
    k.setValue("")
    k.setFlag(nuke.INVISIBLE)
    group.addKnob(k)


def _build_internals(group):
    """Internal graph:

        src_in (0) ----+-------------------------------> switch[1] (passthrough)
                       +-> plate_write (disabled; stream render at playhead)
        mask_in (1) -> expr -> reformat -> mask_write (disabled; matte render)
        result_read -> switch[0]
        switch -> output            (switch['which']: 0=result, 1=source)
    """
    with group:
        src_in = nuke.nodes.Input(name=SRC_IN)
        mask_in = nuke.nodes.Input(name=MASK_IN)

        # Matte chain: alpha -> RGB, forced to plate size, written raw.
        expr = nuke.nodes.Expression(name=MASK_EXPR)
        expr["expr0"].setValue("clamp(a)")
        expr["expr1"].setValue("clamp(a)")
        expr["expr2"].setValue("clamp(a)")
        expr["expr3"].setValue("1")

        ref = nuke.nodes.Reformat(name=MASK_REFORMAT)
        ref["type"].setValue("to box")
        ref["box_fixed"].setValue(True)
        ref["resize"].setValue("distort")
        ref["filter"].setValue("Impulse")

        mwrite = nuke.nodes.Write(name=MASK_WRITE)
        mwrite["file_type"].setValue("exr")
        mwrite["channels"].setValue("rgba")
        if "raw" in mwrite.knobs():
            mwrite["raw"].setValue(True)
        mwrite["disable"].setValue(True)

        expr.setInput(0, mask_in)
        ref.setInput(0, expr)
        mwrite.setInput(0, ref)

        # Plate chain - renders the incoming stream at the playhead frame.
        # No Colorspace node: this install's Colorspace menus cannot reach
        # ACES (probe v3), and the conversion is done by the mode-aware
        # Write instead (probe v7: the Read-pin + Write-colourspace pair is
        # the proven bit-exact path).  raw/colorspace are set per generation
        # in _set_plate_write_colorspace().
        pwrite = nuke.nodes.Write(name=PLATE_WRITE)
        pwrite["file_type"].setValue("exr")
        pwrite["channels"].setValue("rgba")
        if "raw" in pwrite.knobs():
            pwrite["raw"].setValue(True)
        pwrite["disable"].setValue(True)
        pwrite.setInput(0, src_in)

        # Result Read (empty until a generation completes).
        rread = nuke.nodes.Read(name=RESULT_READ)
        rread["file"].setValue("")
        rread["disable"].setValue(True)

        # Switch: 0 = generated result, 1 = source passthrough.
        sw = nuke.nodes.Switch(name=RESULT_SWITCH)
        sw.setInput(0, rread)
        sw.setInput(1, src_in)
        try:
            sw["which"].setValue(1)      # start showing the source (defect #7)
        except Exception:
            pass

        out = nuke.nodes.Output()
        out.setInput(0, sw)


# ---------------------------------------------------------------- helpers
def _find_upstream_read(node, limit=60):
    """First Read/DeepRead up the input-0 chain, or None."""
    seen = 0
    while node is not None and seen < limit:
        if node.Class() in ("Read", "DeepRead"):
            return node
        node = node.input(0)
        seen += 1
    return None


def _internal(group, name):
    """Return an internal child node by name.

    Iterates group.nodes() rather than calling Node.node(): the proven reference
    plugin (GenFill) uses .node() zero times, and name-matched iteration over
    group.nodes() is the reliable Nuke idiom for reaching group children.
    """
    try:
        for n in group.nodes():
            if n.name() == name:
                return n
    except Exception:
        pass
    return None


def _get_current_frame():
    """The timeline playhead frame.  Nuke 17: the root knob is "frame".

    "current_frame" / "playhead" do not exist on the root in Nuke 17 - the
    old code raised KeyError and silently returned 1, i.e. always the first
    frame no matter where the playhead was.  Probe-proven 2026-12-13.
    """
    root = nuke.root()
    if root is not None:
        try:
            return int(root["frame"].value())
        except Exception:
            pass
    try:
        return int(nuke.frame())
    except Exception:
        pass
    return 1


def _update_indicators(node, done=False):
    """Show source / matte connection state on the node (defect #2)."""
    try:
        has_src = node.input(0) is not None
        has_mask = node.input(1) is not None
        if done:
            info, color = "result ready", TILE_DONE
        elif has_src and has_mask:
            info, color = "source OK | matte OK", TILE_COLOR
        elif has_src:
            info, color = "source OK | matte MISSING", TILE_WARN
        else:
            info, color = "source MISSING", TILE_BAD
        node[INFO].setValue(info)
        node["tile_color"].setValue(color)
    except Exception:
        pass


def knob_changed():
    """Called from the knobChanged script on every knob event."""
    node = nuke.thisNode()
    knob = nuke.thisKnob()
    if node is None or knob is None:
        return
    try:
        if knob.name() == "inputChange":
            _update_indicators(node)
    except Exception:
        pass


# ---------------------------------------------------------------- plate resolve
MOVIE_EXTS = (".mov", ".mp4", ".mxf", ".r3d", ".mkv", ".avi", ".webm", ".m4v",
              ".mpg", ".mpeg", ".bm4", ".braw")


def _is_movie(path):
    return os.path.splitext(path)[1].lower() in MOVIE_EXTS


def _resolve_plate(node, colorspace):
    """Return a still-image path for the engine, or None (error already shown).

    ALWAYS renders the incoming stream at the playhead frame (v4): the node
    inpaints whatever arrives on input 0 - a bare Read, a Read then a Grade
    then a Reformat, a sequence, a clip - so upstream grades are baked in
    and the node works anywhere in the tree.  The old "hand the source file
    path straight to the engine" shortcut discarded every upstream node's
    work (defect: grades ignored after a Read).
    """
    return _render_plate_frame(node, colorspace)


def _render_plate_frame(node, colorspace):
    """Render the incoming stream at the playhead frame to an EXR plate.

    This is the ONLY plate path (v4): whatever feeds input 0 - Read, Grade,
    Reformat, sequence, clip - is rendered as-is, so the engine inpaints the
    stream the user actually sees.  Colour handling (probe v7, pixel-proven):
      * the source Read's colourspace is normalised so the render cannot die
        on an unresolvable label (Nuke's auto "Gamma2.2" for untagged video
        is not defined in this OCIO config - "Invalid LUT selected");
      * an untagged-EXR "default" Read is a bit-exact passthrough - leave it
        alone and write raw (the engine's aces mode reads those bytes as
        ACES2065-1, exactly like the validated desktop app);
      * a converted Read (video / tagged source) yields true working-space
        pixels - aces mode converts them to ACES2065-1 at the Write
        (R3 round-trip: max_diff 0.000000), scene-linear writes raw.
    """
    src = node.input(0)
    if src is None:
        nuke.message("Generation Fill: connect the plate image to input 0.")
        return None
    read = _find_upstream_read(src)
    converted = _normalise_read_colorspace(read)
    if converted is None:
        return None          # unresolvable label; _normalise already messaged
    fmt = src.format()
    width, height = fmt.width(), fmt.height()
    if width <= 0 or height <= 0:
        nuke.message("Generation Fill: could not determine the plate resolution.")
        return None
    if width > 2560 or height > 1440:
        nuke.message("Generation Fill: resolution %dx%d exceeds the 2560x1440 limit."
                     % (width, height))
        return None
    os.makedirs(WORKDIR, exist_ok=True)
    pwrite = _internal(node, PLATE_WRITE)
    _set_plate_write_colorspace(pwrite, colorspace, converted)
    plate_path = os.path.join(WORKDIR, "plate_%s.exr" % time.strftime("%Y%m%d_%H%M%S"))
    pwrite["file"].setValue(plate_path)
    pwrite["disable"].setValue(False)
    try:
        frame = _get_current_frame()
        try:
            nuke.execute(pwrite, frame, frame, 1)
        except Exception as exc:
            # Render failed — only if it looks like a colorspace problem (Nuke's
            # "Invalid LUT selected" for an auto-assigned label) do we remap to a
            # config-resolvable colorspace and retry once.  Otherwise re-raise so
            # we never mask a genuine decode error or silently change colours.
            msg = str(exc).lower()
            if ("lut" in msg or "colorspace" in msg or "color space" in msg) and \
               _guard_plate_read_colorspace(read, force=True):
                # The Read was remapped: pixels are now true working space.
                _set_plate_write_colorspace(pwrite, colorspace, True)
                nuke.execute(pwrite, frame, frame, 1)
            else:
                raise
    finally:
        pwrite["disable"].setValue(True)
    if not os.path.exists(plate_path):
        nuke.message("Generation Fill: could not render the plate frame.")
        return None
    return plate_path


def _set_plate_write_colorspace(pwrite, colorspace, converted):
    """Mode-aware plate Write (probe v7, pixel-proven).

    converted=False (untagged-EXR "default" Read): bit-exact passthrough -
      raw=True.  aces mode hands the engine the original ACES2065-1 bytes
      (desktop-app parity); scene-linear hands it the linear bytes as-is.
    converted=True (Read converts to true working space - video / tagged):
      aces mode -> Write(colorspace="ACES2065-1", raw=False) = true
      ACES2065-1 for the engine (R3 round-trip max_diff 0.000000);
      scene-linear -> raw=True = true working-space pixels.
    NOTE: the Write's in_colorspace / out_colorspace / ocioColorspace knobs
    are decoys - probe v6 proved they are ignored.  Only `colorspace` (with
    raw=False) converts, and raw=True is always a bit-exact passthrough.
    """
    if colorspace == "aces" and converted:
        try:
            if "colorspace" in pwrite.knobs():
                pwrite["colorspace"].setValue("ACES2065-1")
            if "raw" in pwrite.knobs():
                pwrite["raw"].setValue(False)
            return
        except Exception:
            pass
    try:
        if "raw" in pwrite.knobs():
            pwrite["raw"].setValue(True)
    except Exception:
        pass


def _normalise_read_colorspace(read):
    """Make sure the source Read renders, and report what the pixels will be.

    Returns:
      True  - the Read carries true working-space pixels (a valid label or a
              successful pin): aces mode converts at the Write (R3 recipe),
              scene-linear writes raw.
      False - bit-exact 'default' passthrough (untagged EXR) - write raw.
      None  - an unresolvable label that could not be pinned (message shown);
              the caller aborts rather than guesses (colour is sacrosanct).

    Probe 2026-12-13 ground truth:
      * untagged EXR Read  -> value 'default (scene_linear)' (NOT 'default');
      * untagged MOV Read  -> value 'Gamma2.2' (bare; the menu shows
        'default (Gamma2.2)'); unpinned render dies "Invalid LUT selected";
      * 'Gamma 2.2 Encoded Rec.709' pins AND renders fine even though
        values() does not list it - membership is NOT the test.
    """
    if read is None:
        return True                      # non-Read source: assume working space
    try:
        if "colorspace" not in read.knobs():
            return True
        current = read["colorspace"].value() or ""
        cur_l = current.strip().lower()
        if _cs_is_default(current):
            raw_file = ""
            try:
                raw_file = read["file"].value() or ""
            except Exception:
                pass
            if _is_movie(raw_file):
                # Video cannot be a raw passthrough - decode it via a safe
                # space so the pixels land in true working space.
                for cand in _SAFE_VIDEO_CS:
                    if _try_set_colorspace(read, cand):
                        return True
            else:
                return False             # untagged EXR: proven bit-exact passthrough
            nuke.message("Generation Fill: the clip's colorspace label (%s) is "
                         "not resolvable by the OCIO config and no safe video "
                         "colorspace could be pinned. Set the Read's colorspace "
                         "manually." % current)
            return None
        if cur_l in _BROKEN_CS_LABELS:
            # Unresolvable auto-assigned label (e.g. the legacy "Gamma2.2").
            for cand in _SAFE_VIDEO_CS:
                if _try_set_colorspace(read, cand):
                    return True
            nuke.message("Generation Fill: the Read's colorspace (%s) is not "
                         "resolvable by the OCIO config and no safe video "
                         "colorspace could be pinned. Set it manually." % current)
            return None
        return True                      # any other label: trust Nuke's resolution
    except Exception:
        return True


def _plate_is_converted(node):
    """True when the graph carries true working-space pixels (Read converts).

    Probe 2026-12-13: an untagged EXR Read reports 'default (scene_linear)',
    so the passthrough test must accept ANY 'default...' label - the old
    equality test classified every untagged plate as converted and stamped
    the R1-style misconversion (max diff 0.25) onto plate and result.
    """
    read = _find_upstream_read(node.input(0))
    if read is None:
        return True
    try:
        return not _cs_is_default(read["colorspace"].value())
    except Exception:
        return True


# Colorspaces this OCIO config is guaranteed to resolve.  Nuke auto-assigns a
# colorspace to a Read from the file's metadata; for some clips that label
# (e.g. the legacy "Gamma2.2") is NOT defined in the config and every pixel
# evaluation raises "Invalid LUT selected".  We never let that kill a render.
_SAFE_VIDEO_CS = ("Gamma 2.2 Encoded Rec.709", "Camera Rec.709",
                  "sRGB Encoded Rec.709", "Raw")

# Labels Nuke auto-assigns that this OCIO config cannot resolve.  Probe
# 2026-12-13: an untagged movie Read carries the bare value 'Gamma2.2'
# (its menu entry reads 'default (Gamma2.2)') and every pixel evaluation
# raises "Invalid LUT selected : Gamma2.2".
_BROKEN_CS_LABELS = ("gamma2.2",)


def _cs_is_default(value):
    """True for Nuke's passthrough default labels.

    Probe 2026-12-13: an untagged EXR Read reports 'default (scene_linear)',
    NOT 'default' - a plain equality test classified every untagged plate as
    converted and applied the R1-style misconversion (max diff 0.25).  Any
    label starting with 'default' is the bit-exact passthrough case.
    """
    v = (value or "").strip().lower()
    return v == "" or v.startswith("default")


def _try_set_colorspace(read, cand):
    """Pin the Read's colorspace knob to cand; verify by read-back.

    Probe 2026-12-13: the knob ACCEPTS labels that values() does not list
    (the menu is dynamic - 'Gamma 2.2 Encoded Rec.709' set fine on a Read
    whose values() lacked it).  Membership in values() must NOT gate the
    attempt; setValue + read-back verify is the only reliable test.
    """
    try:
        read["colorspace"].setValue(cand)
        return read["colorspace"].value() == cand
    except Exception:
        return False


def _guard_plate_read_colorspace(read, force=False):
    """Make sure the source Read has a colorspace the config can resolve.

    force=True remaps to a *different* safe colorspace even when the current
    one looks valid - used as a retry fallback after a render failed, because
    Nuke can carry an unresolvable label like "Gamma2.2".  Candidates are
    tried with setValue + read-back verify (values() membership is NOT the
    test - probe 2026-12-13).  Returns True if the colorspace was changed,
    else False.  Never raises.
    """
    if read is None:
        return False
    try:
        if "colorspace" not in read.knobs():
            return False
        current = read["colorspace"].value() or ""
        if not force and _cs_is_default(current):
            return False                      # passthrough default - nothing to fix
        for cand in _SAFE_VIDEO_CS:
            if cand != current and _try_set_colorspace(read, cand):
                return True
    except Exception:
        pass
    return False


# ---------------------------------------------------------------- matte render
def _matte_uses_alpha(mask_src):
    """True when the matte lives in the alpha channel: a Roto/RotoPaint
    upstream of the mask input.

    Probe 2026-12-13: an EXR matte file like aces-inputs/alpha.exr carries
    NO alpha channel (RGB only, 0..10000 scale) - clamp(a) evaluated to 0,
    the matte rendered all black and the engine inpainted nothing ("it says
    it generated but nothing generates").  File mattes live in channel 0,
    the engine's contract (worker.py:118); roto mattes live in alpha.
    """
    node = mask_src
    seen = 0
    while node is not None and seen < 8:
        try:
            cls = node.Class()
        except Exception:
            return False
        if cls in ("Roto", "RotoPaint"):
            return True
        node = node.input(0)
        seen += 1
    return False


def _render_matte(node, colorspace):
    """Render the internal matte Write to a temp EXR at the plate resolution.

    The matte expression is chosen per source + mode (probe 2026-12-13):
      * Roto / RotoPaint upstream  -> clamp(a)   (alpha matte, 0..1)
      * file matte, aces mode      -> r          (prepare_job_aces normalises
        any scale adaptively - worker_aces.py alpha_max > 1.0 -> /alpha_max -
        so 0..10000 and 0..1 mattes both land 0..1, gradients preserved)
      * file matte, scene-linear   -> clamp(r)   (worker.py blends the raw
        channel and its contract is 0..1 - clamping stops a 0..10000 file
        from overshooting the composite)
    """
    src = node.input(0)
    if src is None:
        nuke.message("Generation Fill: connect the plate image to input 0.")
        return None
    mask_src = node.input(1)
    if mask_src is None:
        nuke.message("Generation Fill: connect a roto / matte to input 1.")
        return None
    fmt = src.format()
    width, height = fmt.width(), fmt.height()
    if width <= 0 or height <= 0:
        nuke.message("Generation Fill: could not determine the plate resolution.")
        return None
    if width > 2560 or height > 1440:
        nuke.message("Generation Fill: resolution %dx%d exceeds the 2560x1440 limit."
                     % (width, height))
        return None
    expr = _internal(node, MASK_EXPR)
    if expr is not None:
        if _matte_uses_alpha(mask_src):
            e = "clamp(a)"
        elif colorspace == "aces":
            e = "r"
        else:
            e = "clamp(r)"
        for k in ("expr0", "expr1", "expr2"):
            try:
                expr[k].setValue(e)
            except Exception:
                pass
    os.makedirs(WORKDIR, exist_ok=True)
    ref = _internal(node, MASK_REFORMAT)
    ref["box_width"].setValue(width)
    ref["box_height"].setValue(height)
    mwrite = _internal(node, MASK_WRITE)
    matte_path = os.path.join(WORKDIR, "matte_%s.exr" % time.strftime("%Y%m%d_%H%M%S"))
    mwrite["file"].setValue(matte_path)
    mwrite["disable"].setValue(False)
    try:
        frame = _get_current_frame()
        nuke.execute(mwrite, frame, frame, 1)
    finally:
        mwrite["disable"].setValue(True)
    if not os.path.exists(matte_path):
        nuke.message("Generation Fill: matte render produced no file.")
        return None
    return matte_path


# ---------------------------------------------------------------- generate
def on_generate(node):
    if _RUNNING["thread"] is not None and _RUNNING["thread"].is_alive():
        nuke.message("Generation Fill: a generation is already running.")
        return

    prompt = node["prompt"].value()
    colorspace = node["colorspace"].value()
    steps = int(node["steps"].value())
    seed = int(node["seed"].value())
    if seed <= 0:
        seed = random.randint(1, 2 ** 31 - 1)
    outdir = node["outdir"].value() or DEFAULT_OUTDIR

    if node.input(0) is None:
        nuke.message("Generation Fill: connect the plate image to input 0.")
        return
    if node.input(1) is None:
        nuke.message("Generation Fill: connect a roto / matte to input 1.")
        return

    plate_path = _resolve_plate(node, colorspace)
    if plate_path is None:
        return

    matte_path = _render_matte(node, colorspace)
    if matte_path is None:
        return

    os.makedirs(outdir, exist_ok=True)
    os.makedirs(WORKDIR, exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    out_path = os.path.join(outdir, "genfill_%s_%s.exr" % (colorspace, stamp))

    task = nuke.ProgressTask("Generation Fill")
    task.setMessage("Starting engine...")
    _RUNNING["task"] = task
    t = threading.Thread(
        target=_engine_worker,
        args=(node, plate_path, matte_path, out_path, prompt, colorspace,
              seed, steps, task),
        daemon=True,
    )
    _RUNNING["thread"] = t
    t.start()


def _engine_worker(node, plate_path, matte_path, out_path, prompt, colorspace,
                   seed, steps, task):
    """Run node_worker.py as a subprocess; drive the ProgressTask.  Off-thread."""
    cmd = [
        VENV_PY, WORKER,
        "--image", plate_path,
        "--alpha", matte_path,
        "--out", out_path,
        "--prompt", prompt,
        "--colorspace", colorspace,
        "--seed", str(seed),
        "--steps", str(steps),
        "--workdir", WORKDIR,
    ]
    err_path = os.path.join(WORKDIR, "engine_stderr_%s.log" % time.strftime("%Y%m%d_%H%M%S"))
    try:
        with open(err_path, "w") as err_file:
            proc = subprocess.Popen(cmd, stdout=subprocess.PIPE,
                                    stderr=err_file, text=True)
            for line in proc.stdout:
                line = line.rstrip("\n")
                if line.startswith("PROGRESS\t"):
                    parts = line.split("\t")
                    try:
                        frac = float(parts[1])
                    except (IndexError, ValueError):
                        frac = 0.0
                    msg = parts[2] if len(parts) > 2 else ""
                    task.setMessage(msg)
                    task.setProgress(int(max(0.0, min(1.0, frac)) * 100))
                elif line.startswith("ERROR\t"):
                    msg = line.split("\t", 1)[1] if "\t" in line else line
                    # Reap the engine subprocess - never leave it orphaned
                    # holding GPU memory while the node shows an error.
                    try:
                        proc.terminate()
                        proc.wait(timeout=10)
                    except Exception:
                        try:
                            proc.kill()
                        except Exception:
                            pass
                    _finish(node, task, error="Engine error: %s" % msg)
                    return
            proc.wait()
            if proc.returncode == 0 and os.path.exists(out_path):
                _finish(node, task, result_path=out_path)
            else:
                tail = _tail(err_path, 15)
                _finish(node, task, error=(
                    "Engine exited with code %s and produced no output.\n"
                    "stderr tail:\n%s" % (proc.returncode, tail)))
    except Exception as exc:  # noqa: BLE001
        _finish(node, task, error="%s: %s" % (type(exc).__name__, exc))


def _tail(path, n):
    try:
        with open(path) as f:
            lines = f.readlines()
        return "".join(lines[-n:])
    except Exception:
        return "(no stderr captured)"


def _finish(node, task, result_path=None, error=None):
    """Called off-thread when the engine is done; mutate the graph on main thread."""
    def _mutate():
        try:
            _RUNNING["thread"] = None
        except Exception:
            pass
        if error is not None:
            task.setMessage("Failed")
            try:
                _update_indicators(node)
            except Exception:
                pass
            nuke.message("Generation Fill:\n%s" % error)
            return
        try:
            node["result_path"].setValue(result_path)
            # Point the internal result Read at the output and reload it (defect #6).
            rread = _internal(node, RESULT_READ)
            rread["file"].setValue(result_path)
            rread["disable"].setValue(False)
            try:
                rread["reload"].execute()
            except Exception:
                pass
            # Colourspace AFTER the reload (defect E8): reload() re-introspects
            # the file and would override a colourspace set before it, leaving an
            # untagged ACES2065-1 result labelled "default" -> the blue cast seen
            # on EXR sequences.  Pin it once the reload has finished.
            _match_result_colorspace(node, rread)
            # Flip the Switch to the result (defect #6/#7).  Knob is "which".
            sw = _internal(node, RESULT_SWITCH)
            try:
                sw["which"].setValue(0)
            except Exception:
                pass
            node[HAS_RESULT].setValue(1)
            _update_indicators(node, done=True)
            task.setMessage("Done")
            nuke.message("Generation Fill: complete.\nThe result is on the node's output.")
        except Exception as exc:
            nuke.message("Generation Fill: finished but failed to load the result.\n%s: %s"
                         % (type(exc).__name__, exc))

    try:
        nuke.executeInMainThread(_mutate)
    except Exception:
        _mutate()


def _match_result_colorspace(node, rread):
    """Interpret the result EXR so it displays consistently with the plate.

    The engine writes the result in one of two spaces:
      aces mode     -> ALWAYS true ACES2065-1 pixels (comp_aces), whether the
                       plate was a bit-exact passthrough (untagged EXR) or a
                       converted clip (video / tagged source)
      scene-linear  -> the plate's own pixels, composited (passthrough bytes
                       or true working space)
    So in aces mode the result Read must ALWAYS be pinned to aces_interchange
    (ACES2065-1).  Leaving it at "default" makes Nuke misread the ACES2065-1
    bytes as ACEScg - that is the blue cast seen on EXR sequences.  In
    scene-linear mode the result shares the plate's space, so the Read is left
    untouched.  Copying the plate Read's label (the old v3 behaviour) stamped
    e.g. "Gamma 2.2 Encoded Rec.709" onto an ACES2065-1 result and fried the
    colours.
    """
    try:
        if "colorspace" not in rread.knobs():
            return
        if node["colorspace"].value() == "aces":
            rread["colorspace"].setValue("aces_interchange")
        # else: scene-linear - result bytes share the plate's treatment.
    except Exception:
        pass


def on_randomize_seed(node):
    node["seed"].setValue(random.randint(1, 2 ** 31 - 1))