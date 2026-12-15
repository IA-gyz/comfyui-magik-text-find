"""Tests for comfyui-magik-text-find (Magik.TextFind).

Run from the workspace root, inside an isolated dev environment (never against
production ComfyUI — see DEV_ENVIRONMENT.md):

    .dev-comfyui/dev-venv/bin/python -m unittest discover -s comfyui-magik-text-find/tests -v

The suite is fully hermetic: it needs no ComfyUI checkout, torch, or network.
The comfy_api.latest surface the node imports is stubbed through sys.modules
with shapes faithful to the verified ComfyUI 0.47.1 interfaces
(comfy_api/latest/_io.py): io.Custom() returns a ComfyTypeIO-like class with
nested Input/Output slot classes; Output(id, display_name, tooltip,
is_output_list) with display_name falling back to id; NodeOutput carries its
positional outputs in .args; Schema collects node_id/display_name/category/
inputs/outputs/description/is_input_list. The pack is loaded as a package
through spec_from_file_location with submodule_search_locations, mirroring
ComfyUI's custom-node loader.

Coverage:
- Word model: whole-word matching, surrounding punctuation ignored,
  hyphen/apostrophe/underscore compounds stay whole, Unicode casefolding.
- target_matches: comma-separated targets, empty/duplicate entries ignored,
  case sensitivity, overlapping matches all reported.
- find_in_text: windowing (inclusive bounds, last=0 = "to the end", clamping,
  degenerate/out-of-order windows), backwards counting converted to
  original-text coordinates, unified empty-result path ("" processed text
  when there are no words or the window is empty), processed-text trimming.
- replace_in_processed_text: replace-all and only-first, {T} original-casing
  insertion, empty replacement deletes matches, longest-match-at-earliest-
  position overlap resolution with no double replacement.
- MagikTextFind.execute: INPUT_IS_LIST handling, scalar wrapping,
  last-value broadcasting of shorter lists, per-item outputs, replace and
  only_first, quadrant selection including invalid-entry filtering, and the
  original-item passthrough of New Text when Replace is off.
- Schema contract: node identity, category, is_input_list, input ids,
  defaults, bounds, optional/force_input flags, tooltips, output ids,
  list-flags and io types (including the custom INT_LIST socket).
- Registration: package exports, comfy_entrypoint returning the extension
  and its node list, backend-only layout.
"""

import asyncio
import importlib.util
import os
import sys
import types
import unittest


PKG_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


# --- comfy_api.latest stubs, faithful to the verified ComfyUI 0.47.1 shapes --

class _StubInput:
    """Stand-in for io.Input slots (String/Int/Boolean Input)."""

    io_type = None

    def __init__(self, id, display_name=None, optional=False, tooltip=None,
                 default=None, min=None, max=None, step=None,
                 force_input=None, **_kwargs):
        self.id = id
        self.display_name = display_name if display_name is not None else id
        self.optional = optional
        self.tooltip = tooltip
        self.default = default
        self.min = min
        self.max = max
        self.step = step
        self.force_input = force_input

    def get_io_type(self):
        return self.io_type


class _StubOutput:
    """Stand-in for io.Output: (id, display_name, tooltip, is_output_list)."""

    io_type = None

    def __init__(self, id=None, display_name=None, tooltip=None,
                 is_output_list=False):
        self.id = id
        self.display_name = display_name if display_name else id
        self.tooltip = tooltip
        self.is_output_list = is_output_list

    def get_io_type(self):
        return self.io_type


def _make_comfy_type(type_name):
    """Mimic ComfyTypeIO: a type exposing nested Input/Output slot classes."""

    class _ComfyType:
        io_type = ""

        class Input(_StubInput):
            io_type = type_name

        class Output(_StubOutput):
            io_type = type_name

    _ComfyType.io_type = type_name
    return _ComfyType


class _StubSchema:
    """Dataclass-like collector for the V3 Schema fields the node uses."""

    def __init__(self, node_id=None, display_name=None, category="sd",
                 inputs=None, outputs=None, hidden=None, description="",
                 is_input_list=False, **_kwargs):
        self.node_id = node_id
        self.display_name = display_name
        self.category = category
        self.inputs = inputs if inputs is not None else []
        self.outputs = outputs if outputs is not None else []
        self.hidden = hidden if hidden is not None else []
        self.description = description
        self.is_input_list = is_input_list


class _StubNodeOutput:
    """Stand-in for io.NodeOutput: positional outputs live in .args."""

    def __init__(self, *args, ui=None, expand=None, block_execution=None):
        self.args = args
        self.ui = ui
        self.expand = expand
        self.block_execution = block_execution

    @property
    def result(self):
        return self.args if len(self.args) > 0 else None

    def __getitem__(self, index):
        return self.args[index]


class _StubComfyExtension:
    """Stand-in for ComfyExtension; the node only subclasses it."""


io_mod = types.ModuleType("comfy_api.latest.io")
io_mod.Custom = _make_comfy_type
io_mod.Schema = _StubSchema
io_mod.ComfyNode = type("ComfyNode", (), {})
io_mod.NodeOutput = _StubNodeOutput
io_mod.String = _make_comfy_type("STRING")
io_mod.Int = _make_comfy_type("INT")
io_mod.Boolean = _make_comfy_type("BOOLEAN")

latest_mod = types.ModuleType("comfy_api.latest")
latest_mod.io = io_mod
latest_mod.ComfyExtension = _StubComfyExtension

comfy_api_pkg = types.ModuleType("comfy_api")
comfy_api_pkg.latest = latest_mod
sys.modules["comfy_api"] = comfy_api_pkg
sys.modules["comfy_api.latest"] = latest_mod

# --- Load the pack as a package, mirroring ComfyUI's custom-node loader -----

_spec = importlib.util.spec_from_file_location(
    "comfyui_magik_text_find",
    os.path.join(PKG_DIR, "__init__.py"),
    submodule_search_locations=[PKG_DIR],
)
assert _spec is not None and _spec.loader is not None
pkg = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = pkg
_spec.loader.exec_module(pkg)

mod = sys.modules["comfyui_magik_text_find.magik_text_find"]

SCHEMA = mod.MagikTextFind.define_schema()
INPUTS = {slot.id: slot for slot in SCHEMA.inputs}
OUTPUTS = {slot.id: slot for slot in SCHEMA.outputs}


def word_spans(text):
    return list(mod._WORD_RE.finditer(text))


def run_node(**kwargs):
    """Invoke execute() as the executor does under INPUT_IS_LIST and return
    the five output lists (found, count, indices, processed, new_text)."""
    defaults = {"first_word_index": 0, "last_word_index": 0,
                "from_start": True, "case_sensitive": False}
    defaults.update(kwargs)
    return mod.MagikTextFind.execute(**defaults).args


class WordModelTests(unittest.TestCase):
    def test_surrounding_punctuation_is_ignored(self):
        self.assertEqual(
            mod.target_matches(word_spans("dog, (dog) dogs!"), "dog", False),
            [(0, 1), (1, 2)],  # "dogs" is a different whole word
        )

    def test_compounds_stay_whole(self):
        text = "well-known don't long_hair"
        self.assertEqual(
            mod.target_matches(word_spans(text), "well-known, don't, long_hair", False),
            [(0, 1), (1, 2), (2, 3)],
        )

    def test_typographic_apostrophe_counts_as_word_internal(self):
        self.assertEqual(
            mod.target_matches(word_spans("don’t fine"), "don’t", False),
            [(0, 1)],
        )

    def test_unicode_casefolding_when_case_insensitive(self):
        # casefold("STRASSE") == "strasse" == casefold("straße")
        self.assertEqual(
            mod.target_matches(word_spans("STRASSE"), "straße", False), [(0, 1)]
        )
        self.assertEqual(
            mod.target_matches(word_spans("STRASSE"), "straße", True), []
        )


class TargetMatchesTests(unittest.TestCase):
    def test_comma_separated_multiword_targets(self):
        self.assertEqual(
            mod.target_matches(word_spans("a lady di smoke"), "lady di", False),
            [(1, 3)],
        )

    def test_case_sensitive_vs_insensitive(self):
        spans = word_spans("Cat CAT cat")
        self.assertEqual(mod.target_matches(spans, "cat", True), [(2, 3)])
        self.assertEqual(
            mod.target_matches(spans, "cat", False), [(0, 1), (1, 2), (2, 3)]
        )

    def test_empty_and_duplicate_target_entries_are_ignored(self):
        # "cat,,cat , dog" deduplicates to {cat, dog}; each occurrence matches.
        self.assertEqual(
            mod.target_matches(word_spans("cat dog cat"), "cat,,cat , dog", False),
            [(0, 1), (1, 2), (2, 3)],
        )

    def test_overlapping_matches_are_all_reported(self):
        self.assertEqual(
            mod.target_matches(word_spans("a b c"), "a b, b c", False),
            [(0, 2), (1, 3)],
        )

    def test_no_match_returns_empty(self):
        self.assertEqual(mod.target_matches(word_spans("cat"), "zebra", False), [])


class FindInTextTests(unittest.TestCase):
    TEXT = "a black cat and a black dog"  # words: a0 black1 cat2 and3 a4 black5 dog6

    def test_basic_search_over_full_text(self):
        found, count, indices, processed = mod.find_in_text(
            self.TEXT, "cat, dog", 0, 0, True, False
        )
        self.assertTrue(found)
        self.assertEqual(count, 2)
        self.assertEqual(indices, [2, 6])
        self.assertEqual(processed, self.TEXT)

    def test_window_bounds_are_inclusive(self):
        found, _, indices, processed = mod.find_in_text(
            self.TEXT, "and", 2, 4, True, False
        )
        self.assertTrue(found)
        self.assertEqual(indices, [3])  # original-text coordinate
        self.assertEqual(processed, "cat and a")

    def test_last_index_zero_means_to_the_end(self):
        found, _, indices, processed = mod.find_in_text(
            self.TEXT, "dog", 5, 0, True, False
        )
        self.assertTrue(found)
        self.assertEqual(indices, [6])
        self.assertEqual(processed, "black dog")

    def test_past_the_end_values_are_clamped(self):
        _, _, indices, processed = mod.find_in_text(
            self.TEXT, "dog", 0, 9999, True, False
        )
        self.assertEqual(indices, [6])
        self.assertEqual(processed, self.TEXT)

    def test_backwards_mode_counts_from_the_end(self):
        # Skip 1 word from the end: window is "a b c d".
        found, count, indices, processed = mod.find_in_text(
            "a b c d e", "c", 1, 0, False, False
        )
        self.assertTrue(found)
        self.assertEqual(indices, [2])  # original-text coordinate
        self.assertEqual(processed, "a b c d")
        # first=0, last=2 from the end: window is "c d e".
        found, count, indices, processed = mod.find_in_text(
            "a b c d e", "e", 0, 2, False, False
        )
        self.assertTrue(found)
        self.assertEqual(indices, [4])
        self.assertEqual(processed, "c d e")

    def test_empty_text_returns_unified_empty_result(self):
        self.assertEqual(
            mod.find_in_text("", "cat", 0, 0, True, False),
            (False, 0, [], ""),
        )

    def test_punctuation_only_text_returns_unified_empty_result(self):
        # Regression: the empty-result paths are unified — text with no words
        # yields "" as Processed Text (it used to return the raw text).
        self.assertEqual(
            mod.find_in_text("!!!", "x", 0, 0, True, False),
            (False, 0, [], ""),
        )

    def test_degenerate_and_out_of_order_windows_return_empty_result(self):
        for first, last in ((3, 1), (99, 0), (9999, 9999)):
            with self.subTest(first=first, last=last):
                self.assertEqual(
                    mod.find_in_text(self.TEXT, "cat", first, last, True, False),
                    (False, 0, [], ""),
                )

    def test_processed_text_trims_outside_an_interior_window(self):
        # An interior window is trimmed to its words on both sides.
        text = "xx cat, dog yy"  # words: xx0 cat1 dog2 yy3
        found, _, indices, processed = mod.find_in_text(
            text, "dog", 1, 2, True, False
        )
        self.assertTrue(found)
        self.assertEqual(indices, [2])  # original-text coordinate
        self.assertEqual(processed, "cat, dog")
        # Windows touching the text bounds keep everything up to the edge;
        # the full window is the original text verbatim.
        _, _, _, edge = mod.find_in_text(text, "yy", 3, 3, True, False)
        self.assertEqual(edge, "yy")
        _, _, _, full = mod.find_in_text(text, "dog", 0, 0, True, False)
        self.assertEqual(full, text)

    def test_case_insensitive_default(self):
        _, _, indices, _ = mod.find_in_text(
            self.TEXT, "BLACK", 0, 0, True, False
        )
        self.assertEqual(indices, [1, 5])


class ReplaceTests(unittest.TestCase):
    def test_replaces_all_occurrences(self):
        self.assertEqual(
            mod.replace_in_processed_text("cat and cat", "cat", "dog", False),
            "dog and dog",
        )

    def test_T_inserts_the_matched_text_with_its_original_casing(self):
        self.assertEqual(
            mod.replace_in_processed_text("Cat and CAT", "cat", "{T}!", False),
            "Cat! and CAT!",
        )

    def test_empty_replacement_removes_matches(self):
        self.assertEqual(
            mod.replace_in_processed_text("cat and dog", "cat", "", False),
            " and dog",
        )

    def test_only_first_replaces_the_earliest_match(self):
        self.assertEqual(
            mod.replace_in_processed_text(
                "cat cat and dog", "cat, dog", "X", False, only_first=True
            ),
            "X cat and dog",
        )

    def test_overlapping_targets_longest_match_at_earliest_position_wins(self):
        # "a b" matches first and consumes the "b", so "b c" is skipped and
        # the untouched "c" survives.
        self.assertEqual(
            mod.replace_in_processed_text("a b c", "a b, b c", "X", False),
            "X c",
        )

    def test_longest_target_wins_at_the_same_start(self):
        # Search reports both (0,1) and (0,2); replacement uses "cat dog".
        self.assertEqual(
            mod.replace_in_processed_text("cat dog x", "cat, cat dog", "X", False),
            "X x",
        )

    def test_no_double_replacement_on_adjacent_matches(self):
        # Both matches replace, and the text between them is preserved.
        self.assertEqual(
            mod.replace_in_processed_text("cat cat", "cat", "!", False),
            "! !",
        )


class ExecuteTests(unittest.TestCase):
    def test_scalar_text_is_wrapped_as_a_single_item(self):
        found, count, indices, processed, new_text = run_node(
            text="cat dog", target="cat"
        )
        self.assertEqual(found, [True])
        self.assertEqual(count, [1])
        self.assertEqual(indices, [[0]])
        self.assertEqual(processed, ["cat dog"])
        self.assertEqual(new_text, ["cat dog"])  # Replace off: original item

    def test_per_item_outputs_for_list_inputs(self):
        found, count, indices, processed, new_text = run_node(
            text=["cat dog", "no match"], target="cat"
        )
        self.assertEqual(found, [True, False])
        self.assertEqual(count, [1, 0])
        self.assertEqual(indices, [[0], []])  # one list of positions per item
        self.assertEqual(processed, ["cat dog", "no match"])
        self.assertEqual(new_text, ["cat dog", "no match"])

    def test_shorter_lists_broadcast_by_repeating_the_last_value(self):
        found, _, _, _, _ = run_node(
            text=["cat", "dog", "bird"], target=["cat", "dog"]
        )
        self.assertEqual(found, [True, True, False])  # item 3 reuses "dog"

    def test_windowing_reaches_the_processed_text_and_indices(self):
        found, count, indices, processed, _ = run_node(
            text=["a b c d e"], target=["c"], first_word_index=[1],
            last_word_index=[3],
        )
        self.assertEqual(found, [True])
        self.assertEqual(count, [1])
        self.assertEqual(indices, [[2]])
        self.assertEqual(processed, ["b c d"])

    def test_replace_with_T_template(self):
        found, count, indices, processed, new_text = run_node(
            text=["cat and cat"], target=["cat"], new=["{T}s"], replace=[True]
        )
        self.assertEqual(count, [2])
        self.assertEqual(indices, [[0, 2]])  # words of "cat and cat"
        self.assertEqual(processed, ["cat and cat"])
        self.assertEqual(new_text, ["cats and cats"])

    def test_new_text_passes_the_original_item_when_replace_is_off(self):
        _, _, indices, processed, new_text = run_node(
            text=["xx cat yy"], target=["cat"], new=["REPLACED"],
            first_word_index=[1], last_word_index=[1], replace=[False],
        )
        self.assertEqual(indices, [[1]])
        self.assertEqual(processed, ["cat"])
        self.assertEqual(new_text, ["xx cat yy"])  # whole original, not window

    def test_only_first(self):
        _, _, _, _, new_text = run_node(
            text=["cat cat"], target=["cat"], new=["dog"], replace=[True],
            only_first=[True],
        )
        self.assertEqual(new_text, ["dog cat"])

    def test_quadrants_unconnected_replaces_all_strings(self):
        _, _, _, _, new_text = run_node(
            text=["cat", "cat", "cat"], target=["cat"], new=["dog"],
            replace=[True], quadrants=None,
        )
        self.assertEqual(new_text, ["dog", "dog", "dog"])

    def test_quadrants_select_list_positions(self):
        _, _, _, _, new_text = run_node(
            text=["cat", "cat", "cat"], target=["cat"], new=["dog"],
            replace=[True], quadrants=[2],
        )
        self.assertEqual(new_text, ["cat", "dog", "cat"])

    def test_quadrants_empty_list_replaces_none(self):
        _, _, _, _, new_text = run_node(
            text=["cat", "cat"], target=["cat"], new=["dog"],
            replace=[True], quadrants=[],
        )
        self.assertEqual(new_text, ["cat", "cat"])

    def test_quadrants_filters_invalid_entries(self):
        # Only the in-range 1-based ints survive: bools, floats, strings and
        # out-of-range values are ignored. Search is unaffected either way.
        found, count, _, _, new_text = run_node(
            text=["cat", "cat", "cat"], target=["cat"], new=["dog"],
            replace=[True], quadrants=[0, 5, True, 2.5, "1", 3],
        )
        self.assertEqual(found, [True, True, True])  # search still runs
        self.assertEqual(count, [1, 1, 1])
        self.assertEqual(new_text, ["cat", "cat", "dog"])  # only index 2


class SchemaTests(unittest.TestCase):
    def test_node_identity(self):
        self.assertEqual(SCHEMA.node_id, "Magik.TextFind")
        self.assertEqual(SCHEMA.display_name, "Magik Text Find")
        self.assertEqual(SCHEMA.category, "Magik/Tool/Text")
        self.assertTrue(SCHEMA.is_input_list)
        self.assertIn("whole-word", SCHEMA.description)

    def test_input_order_defaults_and_flags(self):
        self.assertEqual(
            [slot.id for slot in SCHEMA.inputs],
            ["text", "target", "first_word_index", "last_word_index",
             "from_start", "case_sensitive", "replace", "only_first",
             "new", "quadrants"],
        )
        self.assertTrue(INPUTS["text"].force_input)
        self.assertEqual(INPUTS["target"].default, "")
        for name in ("first_word_index", "last_word_index"):
            self.assertEqual(INPUTS[name].default, 0)
            self.assertEqual(INPUTS[name].min, 0)
            self.assertEqual(INPUTS[name].max, 9999)
        self.assertTrue(INPUTS["from_start"].default)
        self.assertFalse(INPUTS["case_sensitive"].default)
        self.assertFalse(INPUTS["replace"].default)
        self.assertFalse(INPUTS["only_first"].default)
        self.assertEqual(INPUTS["new"].default, "")
        self.assertTrue(INPUTS["quadrants"].optional)
        self.assertTrue(INPUTS["quadrants"].force_input)

    def test_every_slot_has_a_tooltip(self):
        for slot in list(SCHEMA.inputs) + list(SCHEMA.outputs):
            with self.subTest(slot=slot.id):
                self.assertTrue(slot.tooltip)

    def test_output_contract(self):
        self.assertEqual(
            [slot.id for slot in SCHEMA.outputs],
            ["found", "count", "indices", "processed_text", "new_text"],
        )
        for slot in SCHEMA.outputs:
            with self.subTest(slot=slot.id):
                self.assertTrue(slot.is_output_list)
        self.assertEqual(OUTPUTS["found"].get_io_type(), "BOOLEAN")
        self.assertEqual(OUTPUTS["count"].get_io_type(), "INT")
        self.assertEqual(OUTPUTS["indices"].get_io_type(), "INT_LIST")
        self.assertEqual(OUTPUTS["processed_text"].get_io_type(), "STRING")
        self.assertEqual(OUTPUTS["new_text"].get_io_type(), "STRING")


class RegistrationTests(unittest.TestCase):
    def test_package_exports_the_entrypoint(self):
        self.assertEqual(pkg.__all__, ["comfy_entrypoint"])
        self.assertIs(pkg.comfy_entrypoint, mod.comfy_entrypoint)

    def test_entrypoint_returns_extension_with_the_node(self):
        extension = asyncio.run(pkg.comfy_entrypoint())
        self.assertIsInstance(extension, mod.MagikTextFindExtension)
        nodes = asyncio.run(extension.get_node_list())
        self.assertEqual(nodes, [mod.MagikTextFind])

    def test_backend_only_pack(self):
        for frontend_dir in ("js", "web"):
            with self.subTest(directory=frontend_dir):
                self.assertFalse(
                    os.path.isdir(os.path.join(PKG_DIR, frontend_dir))
                )


if __name__ == "__main__":
    unittest.main(verbosity=2)