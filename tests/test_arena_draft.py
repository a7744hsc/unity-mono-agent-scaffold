import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from mono_gameplay.policies.arena_draft import ArenaDraftPolicy


class ArenaDraftReferenceTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.reference = Path(tmp.name)

    def policy(self, *, firestone_patch=None):
        return ArenaDraftPolicy(self.reference, model="o4-mini", effort="medium",
                                diagnostics=self.reference / "llm", firestone_patch=firestone_patch)

    def write_legacy(self, rows):
        (self.reference / "heartharena-card-scores.csv").write_text(
            "draft_class,card_id,score\n" + rows, encoding="utf-8")
        (self.reference / "firestone-underground-classes.csv").write_text(
            "mode,class,win_rate_percent,games,patch\n", encoding="utf-8")

    def write_hsreplay(self, rows):
        (self.reference / "hsreplay-arena-card-stats.json").write_text(json.dumps({
            "source": "https://hsreplay.net/arena/cards/",
            "observed_at": "2026-11-27T14:00:00Z",
            "season": 153,
            "mode": "normal",
            "cards": rows,
        }), encoding="utf-8")

    def write_firestone(self, rows, **scope):
        (self.reference / "firestone-arena-card-stats.json").write_text(json.dumps({
            "source": "https://www.firestoneapp.com/arena/cards/stats",
            "observed_at": "2026-11-29T14:52:04Z",
            "season": 153,
            "patch": "37.0.2",
            "mode": "normal",
            "cards": rows,
            **scope,
        }), encoding="utf-8")

    def test_explicit_decision_timeout_reaches_transport(self):
        self.write_legacy("Mage,X,50\n")
        policy = ArenaDraftPolicy(self.reference, model="gemini-2.5-pro", effort="high",
                                  diagnostics=self.reference / "llm", timeout_ms=240000)
        with patch.object(policy.client, "select_compact", return_value=("0", "test pick", 100)) as client:
            policy.choose({"phase": "card", "underground": True, "deck_class": "MAGE",
                           "total_cards": 0, "deck": [], "options": [
                               {"index": 0, "card": {"card_id": "X", "kind": "MINION", "cost": 2},
                                "package": [], "sideboard": []},
                           ]}, 1)
        self.assertEqual(client.call_args.kwargs["timeout_ms"], 240000)

    def request(self, *, season=153, underground=False, deck_class="MAGE", phase="card", firestone_patch=None):
        def card(card_id):
            return {"card_id": card_id, "name": "display name", "kind": "MINION", "cost": 2}

        return self.policy(firestone_patch=firestone_patch).request({
            "season": season, "phase": phase, "underground": underground, "deck_class": deck_class,
            "total_cards": 1, "deck": [{"count": 1, "card": card("OTHER")}],
            "options": [{"index": 0, "card": card("CORE_EX1_082"),
                         "package": [card("CORE_GIL_558"), card("TTN_860")],
                         "sideboard": [card("CORE_EX1_007")]}],
        })

    def test_core_fallback_keeps_live_ids_and_prefers_exact_class_rating(self):
        self.write_legacy("Mage,EX1_082,53\nMage,CORE_GIL_558,61\nMage,GIL_558,57\n"
                          "Mage,WON_357,59\nNeutral,EX1_007,60\n")
        option = self.request()["options"][0]
        self.assertEqual(option["card"]["card_id"], "CORE_EX1_082")
        self.assertEqual(option["card"]["heartharena_score"], 53)
        self.assertEqual(option["package"][0]["heartharena_score"], 61)
        self.assertIsNone(option["sideboard"][0]["heartharena_score"])

    def test_main_deck_minion_curve_separates_spells_and_excludes_sideboard(self):
        self.write_legacy("Mage,MINION,60\n")
        body = {"card_id": "MINION", "kind": "MINION", "cost": 2}
        spell = {"card_id": "SPELL", "kind": "SPELL", "cost": 2}
        location = {"card_id": "LOCATION", "kind": "LOCATION", "cost": 3}
        snapshot = {
            "season": 153, "phase": "card", "underground": False, "deck_class": "MAGE",
            "total_cards": 5, "deck": [{"card": body, "count": 1}, {"card": spell, "count": 3},
                                       {"card": location, "count": 1}],
            "options": [
                {"index": 0, "card": spell, "package": [], "sideboard": [body]},
                {"index": 1, "card": spell, "package": [body, location], "sideboard": [body]},
            ],
        }
        request = self.policy().request(snapshot)
        self.assertEqual(request["curve"], {"2": 4, "3": 1})
        self.assertEqual(request["printed_minion_curve"], {"2": 1})
        self.assertEqual(request["options"][0]["main_deck_curve_delta"], {
            "curve": {"2": 1}, "printed_minion_curve": {},
        })
        self.assertEqual(request["options"][1]["main_deck_curve_delta"], {
            "curve": {"2": 2, "3": 1}, "printed_minion_curve": {"2": 1},
        })
        self.assertEqual(request["deck"], snapshot["deck"])

    def test_firestone_keeps_heartharena_and_uses_only_exact_stats_for_the_matching_scope(self):
        self.write_legacy("Mage,EX1_082,53\nMage,GIL_558,57\n")
        self.write_firestone([
            {"draft_class": "Mage", "card_id": "CORE_EX1_082",
             "deck_win_rate_percent": 49.2, "drawn_win_rate_percent": None},
            {"draft_class": "Mage", "card_id": "GIL_558",
             "deck_win_rate_percent": 51.0, "deck_games": 25},
            {"draft_class": "Warrior", "card_id": "CORE_GIL_558", "deck_win_rate_percent": 60},
            {"draft_class": "Mage", "card_id": "TTN_860",
             "deck_win_rate_percent": 53.0, "deck_games": 25},
            {"draft_class": "Mage", "card_id": "CORE_EX1_007",
             "drawn_win_rate_percent": 53.0, "drawn_games": 52},
        ])
        request = self.request(firestone_patch="37.0.2")
        option = request["options"][0]
        self.assertEqual(request["firestone_reference"], {
            "source": "https://www.firestoneapp.com/arena/cards/stats",
            "patch": "37.0.2", "season": 153, "mode": "normal", "observed_at": "2026-11-29T14:52:04Z",
        })
        self.assertEqual(option["card"]["card_id"], "CORE_EX1_082")
        self.assertEqual(option["card"]["heartharena_score"], 53)
        self.assertEqual(option["card"]["firestone"], {
            "deck_win_rate_percent": 49.2, "drawn_win_rate_percent": None,
            "deck_games": None, "drawn_games": None,
        })
        self.assertEqual(option["package"][0]["heartharena_score"], 57)
        self.assertIsNone(option["package"][0]["firestone"])
        self.assertEqual(option["package"][1]["firestone"]["deck_games"], 25)
        self.assertIsNone(option["sideboard"][0]["heartharena_score"])
        self.assertEqual(option["sideboard"][0]["firestone"]["drawn_games"], 52)
        self.assertNotIn("firestone", request["deck"][0]["card"])
        for scope in ({"season": 154}, {"season": None}, {"underground": True}, {"underground": None},
                      {"deck_class": "PRIEST"}, {"phase": "hero"}):
            with self.subTest(scope=scope):
                fallback = self.request(firestone_patch="37.0.2", **scope)
                self.assertNotIn("firestone_reference", fallback)
                self.assertNotIn("firestone", fallback["options"][0]["card"])
        self.assertNotIn("firestone_reference", self.request())

    def test_firestone_rejects_mismatched_patch_and_cannot_mix_with_hsreplay_mode(self):
        self.write_legacy("Mage,EX1_082,53\n")
        row = {"draft_class": "Mage", "card_id": "EX1_082", "deck_win_rate_percent": 50}
        self.write_firestone([row])
        with self.assertRaisesRegex(ValueError, "Firestone patch"):
            self.policy(firestone_patch="37.2.0")
        self.write_firestone([row, row])
        with self.assertRaisesRegex(ValueError, "Duplicate Firestone"):
            self.policy(firestone_patch="37.0.2")
        self.write_firestone([row])
        self.write_hsreplay([{**row, "deck_games": 100}])
        with self.assertRaisesRegex(ValueError, "HearthArena"):
            self.policy(firestone_patch="37.0.2")
        self.assertIn("hsreplay", self.request()["options"][0]["card"])

    def test_firestone_opt_in_rejects_missing_or_invalid_data(self):
        self.write_legacy("Mage,EX1_082,53\n")
        row = {"draft_class": "Mage", "card_id": "EX1_082", "deck_win_rate_percent": 50}
        with self.assertRaises(FileNotFoundError):
            self.policy(firestone_patch="37.0.2")
        for scope in ({"mode": "underground"}, {"source": "other"}, {"season": True},
                      {"observed_at": "2026-11-29T14:52:04"}):
            with self.subTest(scope=scope):
                self.write_firestone([row], **scope)
                with self.assertRaisesRegex(ValueError, "Invalid Firestone scope|Firestone observed_at"):
                    self.policy(firestone_patch="37.0.2")
        for fields, error in (
            ({"draft_class": "Neutral"}, "draft class"),
            ({"deck_win_rate_percent": None}, "at least one measured"),
            ({"deck_win_rate_percent": True}, "win rate"),
            ({"drawn_win_rate_percent": 101}, "win rate"),
            ({"drawn_games": 20}, "game count"),
            ({"deck_games": 0}, "game count"),
        ):
            with self.subTest(fields=fields):
                self.write_firestone([{**row, **fields}])
                with self.assertRaisesRegex(ValueError, error):
                    self.policy(firestone_patch="37.0.2")

    def test_scoped_hsreplay_replaces_legacy_without_mixing_metrics(self):
        self.write_legacy("Mage,CORE_EX1_082,53\nMage,GIL_558,57\n")
        self.write_hsreplay([
            {"draft_class": "Mage", "card_id": "EX1_082", "deck_win_rate_percent": 49, "deck_games": 200},
            {"draft_class": "Mage", "card_id": "CORE_EX1_082", "deck_win_rate_percent": 52.3, "deck_games": 300},
            {"draft_class": "Mage", "card_id": "GIL_558", "deck_win_rate_percent": 51, "deck_games": 100},
            {"draft_class": "Warrior", "card_id": "EX1_007", "deck_win_rate_percent": 50, "deck_games": 200},
        ])
        request = self.request()
        option = request["options"][0]
        self.assertEqual(request["hsreplay_reference"]["season"], 153)
        self.assertNotIn("heartharena_score", option["card"])
        self.assertEqual(option["card"]["hsreplay"], {
            "card_id": "CORE_EX1_082", "deck_win_rate_percent": 52.3, "deck_games": 300,
        })
        self.assertEqual(option["package"][0]["hsreplay"]["card_id"], "GIL_558")
        self.assertIsNone(option["sideboard"][0]["hsreplay"])
        for opts in ({"season": 152}, {"season": None}, {"underground": True}, {"deck_class": "WARRIOR"}):
            self.assertIsNone(self.request(**opts)["options"][0]["card"]["hsreplay"])

    def test_hsreplay_file_is_sufficient_without_legacy_tables(self):
        self.write_hsreplay([
            {"draft_class": "Mage", "card_id": "EX1_082", "deck_win_rate_percent": 50, "deck_games": 100},
        ])
        card = self.request()["options"][0]["card"]
        self.assertEqual(card["hsreplay"]["card_id"], "EX1_082")
        self.assertNotIn("heartharena_score", card)

    def test_rejects_bad_hsreplay_scope_or_duplicate_rows_without_falling_back(self):
        self.write_legacy("Mage,EX1_082,53\n")
        row = {"draft_class": "Mage", "card_id": "EX1_082", "deck_win_rate_percent": 50, "deck_games": 100}
        self.write_hsreplay([row, row])
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            self.policy()
        self.write_hsreplay([row])
        file = self.reference / "hsreplay-arena-card-stats.json"
        data = json.loads(file.read_text())
        data["mode"] = "combined"
        file.write_text(json.dumps(data))
        with self.assertRaisesRegex(ValueError, "scope"):
            self.policy()
        for changes in ({"draft_class": "Neutral"}, {"deck_games": 0}, {"deck_win_rate_percent": 120}):
            with self.subTest(changes=changes):
                self.write_hsreplay([{**row, **changes}])
                with self.assertRaisesRegex(ValueError, "Invalid HSReplay class"):
                    self.policy()



if __name__ == '__main__':
    unittest.main()
