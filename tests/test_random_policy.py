from __future__ import annotations

from contextlib import contextmanager
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import types
import unittest
from unittest.mock import patch

from mono_gameplay.policies import random as rp
from mono_gameplay import policy_api as sp
from mono_gameplay import decision_protocol_v1 as p
from mono_gameplay import game_adapter as adapters
from mono_gameplay import policy_client as clients
from mono_gameplay import decision_loop as loop
from mono_gameplay import decision_protocol_v2 as wire
from mono_gameplay import policy_service as service
from mono_gameplay import decision_store as stores
from tests.module_stubs import module_stub


@contextmanager
def running_service(directory: Path, policy="random", *, seed: int | None = None):
    state = service.PolicyServiceState(directory, policy=policy, seed=seed)
    server = service.PolicyHTTPServer(("127.0.0.1", 0), state)
    worker = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01})
    worker.start()
    try:
        yield state, f"http://127.0.0.1:{server.server_port}"
    finally:
        server.shutdown()
        server.server_close()
        worker.join(timeout=3)
        if worker.is_alive():
            raise RuntimeError("Owned v2 HTTP service did not stop.")


def _ent(
    eid: int,
    card_id: str,
    zone: str,
    pos: int | None,
    controller: str,
    card_type: str,
    *,
    cost: int | None = 1,
    atk: int | None = 1,
    hp: int | None = 2,
    keywords: list[str] | None = None,
) -> dict:
    is_hero = card_type == "hero"
    is_wep = card_type == "weapon"
    return {
        "entity_id": eid,
        "card_id": card_id,
        "card_type": card_type,
        "controller": controller,
        "visibility": "self" if (controller == "self" and zone == "hand") else "public",
        "zone": zone,
        "position": pos,
        "attributes": {
            "attack": atk,
            "health": hp,
            "max_health": hp,
            "armor": 0 if is_hero else None,
            "cost": cost,
            "cost_currency": "mana" if cost is not None else None,
            "durability": 2 if is_wep else None,
            "attacks_remaining": 1 if zone in ("play", "hero") else None,
            "exhausted": False,
            "silenced": False,
            "dormant": False,
            "charges": 2 if card_type == "location" else None,
        },
        "keywords": keywords or [],
        "effects": [],
        "counters": {},
    }


def _rich_main_snapshot() -> tuple[dict, dict]:
    """Build a real Adapter-emitted v2 ObservationResult & decision_request covering all main-phase slot families."""
    from mono_gameplay import game_observation as observations

    base_req = p.loads((p.ROOT / "docs/strategy-api/examples/decision-request.synthetic.json").read_bytes(), p.REQUEST_BYTES)
    obs = deepcopy(base_req["observation"])
    entities = sorted(
        [
            _ent(10, "HERO_01", "hero", None, "self", "hero", cost=None, atk=2, hp=30),
            _ent(11, "HERO_01bp", "hero_power", None, "self", "hero_power", cost=2, atk=None, hp=None),
            _ent(12, "WEP_01", "weapon", None, "self", "weapon", cost=2, atk=3, hp=2),
            _ent(20, "HERO_08", "hero", None, "opponent", "hero", cost=None, atk=0, hp=28),
            _ent(21, "HERO_08bp", "hero_power", None, "opponent", "hero_power", cost=2, atk=None, hp=None),
            _ent(30, "MIN_SELF_0", "play", 0, "self", "minion", cost=2, atk=3, hp=2, keywords=["taunt"]),
            _ent(31, "LOC_SELF_1", "play", 1, "self", "location", cost=3, atk=None, hp=2),
            _ent(40, "MIN_OPP_0", "play", 0, "opponent", "minion", cost=3, atk=4, hp=4),
            _ent(50, "SPELL_0", "hand", 0, "self", "spell", cost=1, atk=None, hp=None),
            _ent(51, "MIN_HAND_1", "hand", 1, "self", "minion", cost=2, atk=2, hp=3, keywords=["battlecry"]),
            _ent(52, "WEP_HAND_2", "hand", 2, "self", "weapon", cost=3, atk=3, hp=2),
            _ent(53, "DISG_HAND_3", "hand", 3, "self", "minion", cost=4, atk=1, hp=1),
        ],
        key=lambda r: r["entity_id"],
    )
    obs["entities"] = entities
    obs["self"].update(
        hero_entity_id=10,
        hero_power_entity_ids=[11],
        weapon_entity_id=12,
        board_entity_ids=[30, 31],
        hand_entity_ids=[50, 51, 52, 53],
        secret_entity_ids=[],
        graveyard_entity_ids=[],
    )
    obs["self"]["resources"].update(mana_available=8, mana_max=8, mana_used=0)
    obs["opponent"].update(
        hero_entity_id=20,
        hero_power_entity_ids=[21],
        weapon_entity_id=None,
        board_entity_ids=[40],
        graveyard_entity_ids=[],
    )
    obs = p.new_observation(obs, "rich-obs-1", 100001)

    catalog = {
        "version": "synthetic-catalog-rich",
        "locale": "enUS",
        "cards": [
            {
                "card_id": row["card_id"],
                "name": row["card_id"],
                "text": "",
                "card_type": row["card_type"],
                "classes": ["warrior"],
                "tribes": [],
                "base_cost": row["attributes"]["cost"],
                "base_attack": row["attributes"]["attack"],
                "base_health": row["attributes"]["max_health"],
                "base_durability": row["attributes"]["durability"],
                "keywords": row["keywords"],
            }
            for row in entities
        ],
    }
    raw_actions = [
        {"kind": "end_turn"},
        {"kind": "hero_power", "source_entity_id": 11, "target_entity_id": None},
        {"kind": "hero_power", "source_entity_id": 11, "target_entity_id": 40},
        {"kind": "cast_spell", "source_entity_id": 50, "target_entity_id": None},
        {"kind": "cast_spell", "source_entity_id": 50, "target_entity_id": 20},
        {"kind": "play_minion", "source_entity_id": 51, "placement": {"mode": "before_entity", "entity_id": 30, "side": "self"}},
        {"kind": "play_minion", "source_entity_id": 51, "placement": {"mode": "rightmost", "side": "self"}},
        {"kind": "play_weapon", "source_entity_id": 52},
        {"kind": "play_minion", "source_entity_id": 53, "placement": {"mode": "before_entity", "entity_id": 40, "side": "opponent"}},
        {"kind": "play_minion", "source_entity_id": 53, "placement": {"mode": "rightmost", "side": "opponent"}},
        {"kind": "activate_location", "source_entity_id": 31, "target_entity_id": None},
        {"kind": "activate_location", "source_entity_id": 31, "target_entity_id": 30},
        {"kind": "attack", "source_entity_id": 10, "target_entity_id": 20},
        {"kind": "attack", "source_entity_id": 30, "target_entity_id": 40},
    ]
    caps = {
        "action_kinds": ["end_turn", "hero_power", "cast_spell", "play_minion", "play_weapon", "activate_location", "attack"],
        "placement_modes": ["before_entity", "rightmost"],
        "mulligan_modes": ["keep_all", "replace_subset"],
        "choice_kinds": ["general_single"],
        "attack_sources": ["hero", "minion"],
        "sequence_supported": True,
        "targeted_minion_supported": False,
    }
    binding = {"client_build": "synthetic-build", "source": "synthetic", "match": "synthetic-match-rich"}

    class _RichDriver:
        scope = "synthetic_v2"
        def __init__(self):
            self.n = 0
        def capture(self):
            self.n += 1
            cur_obs = p.new_observation(obs, f"rich-obs-{self.n}", 100000 + self.n)
            return observations.Frame(cur_obs, catalog, deepcopy(raw_actions), caps, binding)

    with tempfile.TemporaryDirectory() as tmp:
        journal = stores.DecisionStore(Path(tmp) / "j")
        adapter = adapters.GameAdapter(_RichDriver(), journal, loop.synthetic_binding())
        adapter.bind_contract("contract-test")
        obs_result = adapter.observe()

    wire.validate(obs_result, "ObservationResult")
    request = {
        "schema_version": wire.VERSION,
        "message_type": "decision_request",
        "request_id": "req-main-1",
        "contract_id": "contract-test",
        "decision_seq": 1,
        "decision_budget_ms": 5000,
        "plan_budget_ms": 15000,
        "max_actions": 8,
        "payload": obs_result,
    }
    wire.validate(request, "decision_request")
    return obs_result, request


class FixedTargetModel(rp.SlotLogitModel):
    """Deterministic stub neural model setting explicit logits to verify masking & argmax."""

    def __init__(self, slot_scores: dict[int, float]):
        self.slot_scores = dict(slot_scores)

    def model_metadata(self) -> dict:
        return {"model_type": "fixed_target_test"}

    def infer_logits(self, encoded: rp.EncodedState) -> list[float]:
        out = [-5.0] * rp.ACTION_SPACE_SIZE
        for idx, score in self.slot_scores.items():
            out[idx] = score
        return out


class MockLlmPolicy(sp.PolicyBackend):
    """Demonstrates that a future LLM policy plugs into the exact same PolicyBackend interface."""

    def descriptor(self) -> sp.PolicyDescriptor:
        return sp.PolicyDescriptor(
            name="mock_llm_policy",
            version="llm-mock-v1",
            backend_kind="llm",
            artifact_sha256=hashlib.sha256(b"mock_llm_policy").hexdigest(),
            config={"model": "mock-chat-v1"},
        )

    def decide(self, policy_input: sp.PolicyInput) -> sp.PolicyDecision:
        # Picks the last offered legal candidate purely via readable candidate list, no slot encoding needed.
        picked = policy_input.legal_actions[-1]
        return sp.PolicyDecision.act(picked["candidate_id"], reason=f"llm picked {picked['action']['kind']}")


class BrokenHallucinatingPolicy(sp.PolicyBackend):
    """Returns a non-existent candidate_id to verify PolicyBackend boundary enforcement."""

    def descriptor(self) -> sp.PolicyDescriptor:
        return sp.PolicyDescriptor(
            name="broken_policy",
            version="v0",
            backend_kind="llm",
            artifact_sha256="f" * 64,
        )

    def decide(self, policy_input: sp.PolicyInput) -> sp.PolicyDecision:
        return sp.PolicyDecision.act("cand-does-not-exist", reason="hallucinated")


class RandomPolicyAndInterfaceTests(unittest.TestCase):
    def test_all_12_v2_action_families_map_bijectively_without_collision(self):
        obs_result, _ = _rich_main_snapshot()
        snap = obs_result["snapshot"]
        encoded = rp.encode_snapshot(snap)

        self.assertEqual(len(encoded.global_features), rp.GLOBAL_DIM)
        self.assertEqual(len(encoded.entity_features), rp.NUM_ENTITY_SLOTS)
        self.assertEqual(len(encoded.entity_features[0]), rp.ENTITY_DIM)
        self.assertEqual(len(encoded.action_mask), rp.ACTION_SPACE_SIZE)
        self.assertEqual(sum(encoded.action_mask), len(snap["legal_actions"]))
        self.assertEqual(len(encoded.slot_to_candidate), len(snap["legal_actions"]))

        obs = snap["state"]["observation"]
        expected_slots_by_index = {
            0: rp.SLOT_END_TURN,
            1: rp.SLOT_HERO_POWER_UNTARGETED,
            2: rp.SLOT_HERO_POWER_TARGETED_BASE + 9,  # opp_board[0] -> target slot 9
            3: rp.SLOT_PLAY_HAND_UNTARGETED_BASE + 0,  # hand[0] untargeted spell
            4: rp.SLOT_PLAY_HAND_TARGETED_BASE + 0 * 16 + 8,  # hand[0] -> opp_hero (8)
            5: rp.SLOT_PLAY_SELF_BOARD_BASE + 1 * 8 + 0,  # hand[1] before self_board[0] -> pos 0
            6: rp.SLOT_PLAY_SELF_BOARD_BASE + 1 * 8 + 2,  # hand[1] rightmost on 2-minion board -> pos 2
            7: rp.SLOT_PLAY_HAND_UNTARGETED_BASE + 2,  # hand[2] play_weapon
            8: rp.SLOT_PLAY_OPP_BOARD_BASE + 3 * 8 + 0,  # hand[3] disguised before opp_board[0] -> pos 0
            9: rp.SLOT_PLAY_OPP_BOARD_BASE + 3 * 8 + 1,  # hand[3] disguised rightmost on 1-minion opp board -> pos 1
            10: rp.SLOT_ACTIVATE_LOC_UNTARGETED_BASE + 1,  # self_board[1] untargeted location
            11: rp.SLOT_ACTIVATE_LOC_TARGETED_BASE + 1 * 16 + 1,  # self_board[1] -> self_board[0] (target slot 1)
            12: rp.SLOT_ATTACK_BASE + 0 * 8 + 0,  # self_hero (0) -> opp_hero (0)
            13: rp.SLOT_ATTACK_BASE + 1 * 8 + 1,  # self_board[0] (1) -> opp_board[0] (1)
        }
        for action_idx, exp_slot in expected_slots_by_index.items():
            cid = snap["legal_actions"][action_idx]["candidate_id"]
            self.assertEqual(encoded.slot_to_candidate[exp_slot]["candidate_id"], cid)
            self.assertTrue(encoded.action_mask[exp_slot])
            self.assertTrue(rp.describe_slot(exp_slot))

        # Verify continuation phases: mulligan, select_entities + confirm, select_option, select_target
        mulligan_obs = deepcopy(obs)
        mulligan_obs["phase"] = "mulligan"
        mulligan_obs["choice"] = {
            "choice_id": 1,
            "kind": "mulligan",
            "source_entity_id": None,
            "min_picks": 0,
            "max_picks": 3,
            "candidate_entity_ids": [50, 51, 52],
            "mulligan_replace_entity_ids": [],
        }
        self.assertEqual(
            rp.encode_action_slot(mulligan_obs, {"kind": "mulligan", "replace_entity_ids": [50, 52]}),
            rp.SLOT_MULLIGAN_MASK_BASE + 0b101,
        )

        multi_obs = deepcopy(obs)
        multi_obs["phase"] = "choice"
        multi_obs["choice"] = {
            "choice_id": 2,
            "kind": "general_multi",
            "source_entity_id": 50,
            "min_picks": 0,
            "max_picks": 2,
            "candidate_entity_ids": [50, 51, 52],
            "chosen_entity_ids": [51],
        }
        self.assertEqual(
            rp.encode_action_slot(multi_obs, {"kind": "select_entities", "choice_id": 2, "entity_ids": [52]}),
            rp.SLOT_CHOOSE_BASE + 2,
        )
        self.assertEqual(
            rp.encode_action_slot(multi_obs, {"kind": "confirm", "choice_id": 2}),
            rp.SLOT_CONFIRM,
        )

        option_obs = deepcopy(obs)
        option_obs["phase"] = "option"
        self.assertEqual(
            rp.encode_action_slot(
                option_obs,
                {"kind": "select_option", "source_entity_id": 51, "option_id": "sub-1", "target_entity_id": 99},
            ),
            rp.SLOT_CHOOSE_BASE + 1,
        )

        target_obs = deepcopy(obs)
        target_obs["phase"] = "target"
        self.assertEqual(
            rp.encode_action_slot(
                target_obs,
                {"kind": "select_target", "source_entity_id": 51, "option_id": None, "target_entity_id": 40},
            ),
            rp.SLOT_SELECT_TARGET_BASE + 9,
        )

    def test_universal_extension_slots_678_to_780_preserve_legacy_slots_and_map_bijectively(self):
        # Legacy boundaries must never shift so existing slot checkpoints stay aligned on 0..677.
        self.assertEqual(rp.SLOT_SELECT_TARGET_BASE, 662)
        self.assertEqual(rp.SLOT_PLAY_HERO_BASE, 678)
        self.assertEqual(rp.ACTION_SPACE_SIZE, 781)

        obs_result, _ = _rich_main_snapshot()
        obs = deepcopy(obs_result["snapshot"]["state"]["observation"])
        obs["entities"].extend([
            _ent(54, "HERO_CARD_4", "hand", 4, "self", "hero", cost=6, atk=None, hp=30),
            _ent(60, "SEC_SELF_0", "secret", 0, "self", "spell", cost=2, atk=None, hp=None),
            _ent(22, "WEP_OPP_0", "weapon", None, "opponent", "weapon", cost=3, atk=3, hp=2),
        ])
        obs["self"]["hand_entity_ids"].append(54)
        obs["self"]["secret_entity_ids"] = [60]
        obs["opponent"]["weapon_entity_id"] = 22

        universal_cases = [
            ({"kind": "play_hero", "source_entity_id": 54}, rp.SLOT_PLAY_HERO_BASE + 4),
            ({"kind": "trade", "interaction_id": None, "source_entity_id": 50, "target_entity_id": None, "option_id": "tradeable", "quantity": 1}, rp.SLOT_TRADE_HAND_BASE + 0),
            ({"kind": "forge", "interaction_id": None, "source_entity_id": 51, "target_entity_id": None, "option_id": "forge", "quantity": 1}, rp.SLOT_FORGE_HAND_BASE + 1),
            ({"kind": "activate_ability", "interaction_id": None, "source_entity_id": 50, "target_entity_id": None, "option_id": "prepare", "quantity": 1}, rp.SLOT_PREPARE_HAND_BASE + 0),
            ({"kind": "activate_ability", "interaction_id": None, "source_entity_id": 52, "target_entity_id": None, "option_id": "interactable_object", "quantity": 1}, rp.SLOT_ACTIVATE_HAND_ABILITY_BASE + 2),
            ({"kind": "activate_ability", "interaction_id": None, "source_entity_id": 30, "target_entity_id": None, "option_id": "suboption_ability", "quantity": 1}, rp.SLOT_ACTIVATE_BOARD_ABILITY_BASE + 0),
            ({"kind": "activate_ability", "interaction_id": None, "source_entity_id": 30, "target_entity_id": None, "option_id": "interactable_object", "quantity": 1}, rp.SLOT_ACTIVATE_BOARD_ABILITY_BASE + 7 + 0),
            ({"kind": "activate_ability", "interaction_id": None, "source_entity_id": 10, "target_entity_id": None, "option_id": "other_ability", "quantity": 1}, rp.SLOT_ACTIVATE_OTHER_ABILITY_BASE + 0),
            ({"kind": "activate_ability", "interaction_id": None, "source_entity_id": 12, "target_entity_id": None, "option_id": "other_ability", "quantity": 1}, rp.SLOT_ACTIVATE_OTHER_ABILITY_BASE + 1),
            ({"kind": "activate_ability", "interaction_id": None, "source_entity_id": 11, "target_entity_id": None, "option_id": "other_ability", "quantity": 1}, rp.SLOT_ACTIVATE_OTHER_ABILITY_BASE + 2),
            ({"kind": "activate_ability", "interaction_id": None, "source_entity_id": 60, "target_entity_id": None, "option_id": "other_ability", "quantity": 1}, rp.SLOT_ACTIVATE_OTHER_ABILITY_BASE + 3),
            ({"kind": "select_target", "source_entity_id": 50, "option_id": None, "target_entity_id": 12}, rp.SLOT_SELECT_NONCHAR_TARGET_BASE + 0),
            ({"kind": "select_target", "source_entity_id": 50, "option_id": None, "target_entity_id": 22}, rp.SLOT_SELECT_NONCHAR_TARGET_BASE + 1),
            ({"kind": "select_target", "source_entity_id": 50, "option_id": None, "target_entity_id": 11}, rp.SLOT_SELECT_NONCHAR_TARGET_BASE + 2),
            ({"kind": "select_target", "source_entity_id": 50, "option_id": None, "target_entity_id": 21}, rp.SLOT_SELECT_NONCHAR_TARGET_BASE + 3),
            ({"kind": "select_target", "source_entity_id": 50, "option_id": None, "target_entity_id": 51}, rp.SLOT_SELECT_NONCHAR_TARGET_BASE + 4 + 1),
            ({"kind": "select_target", "source_entity_id": 50, "option_id": None, "target_entity_id": 60}, rp.SLOT_SELECT_NONCHAR_TARGET_BASE + 4 + rp.MAX_HAND_SLOTS + 0),
        ]
        seen_slots = set()
        for act, exp_slot in universal_cases:
            slot = rp.encode_action_slot(obs, act)
            self.assertEqual(slot, exp_slot)
            self.assertNotIn(slot, seen_slots)
            seen_slots.add(slot)
            self.assertTrue(rp.describe_slot(slot))

    def test_masked_softmax_blocks_illegal_slots_and_normalizes_legal_probabilities(self):
        obs_result, request = _rich_main_snapshot()
        # Slot 1 is confirm (ILLEGAL in main_action); give it a huge +10000 logit to prove it gets masked out.
        # Slot SLOT_ATTACK_BASE (index 12: hero -> opp_hero) is LEGAL; give it +12.5 so it wins among legal actions.
        winning_legal_slot = rp.SLOT_ATTACK_BASE
        expected_cid = obs_result["snapshot"]["legal_actions"][12]["candidate_id"]
        model = FixedTargetModel({rp.SLOT_CONFIRM: 10000.0, winning_legal_slot: 12.5, rp.SLOT_END_TURN: 11.5})
        policy = rp.SlotModelPolicy(model, name="fixed_slot_test")
        response = sp.execute_policy_request(policy, request)

        self.assertEqual(response["status"], "act")
        self.assertEqual(response["actions"][0]["candidate_id"], expected_cid)
        sel = policy.last_selection
        assert sel is not None
        self.assertEqual(sel.slot_index, winning_legal_slot)
        self.assertEqual(sel.probabilities[rp.SLOT_CONFIRM], 0.0)
        for idx, allowed in enumerate(policy.last_encoded.action_mask):
            if not allowed:
                self.assertEqual(sel.probabilities[idx], 0.0)
        self.assertAlmostEqual(sum(sel.probabilities), 1.0, places=9)

    def test_random_policy_seed_reproducibility_and_exploration(self):
        _, request = _rich_main_snapshot()
        pol_a = rp.RandomPolicy(seed=20260420)
        pol_b = rp.RandomPolicy(seed=20260420)

        seq_a = [sp.execute_policy_request(pol_a, request)["actions"][0]["candidate_id"] for _ in range(10)]
        seq_b = [sp.execute_policy_request(pol_b, request)["actions"][0]["candidate_id"] for _ in range(10)]
        self.assertEqual(seq_a, seq_b)

        seen = {rp.decide(request, seed=s)["actions"][0]["candidate_id"] for s in range(40)}
        self.assertGreaterEqual(len(seen), 5)

    def test_policy_api_interface_hides_backend_details_and_enforces_legal_candidates(self):
        _, request = _rich_main_snapshot()

        # Both fixed-slot RandomPolicy and prompt-style MockLlmPolicy satisfy PolicyBackend seamlessly.
        llm_resp = sp.execute_policy_request(MockLlmPolicy(), request)
        self.assertEqual(llm_resp["status"], "act")
        self.assertEqual(llm_resp["actions"][0]["candidate_id"], request["payload"]["snapshot"]["legal_actions"][-1]["candidate_id"])

        with self.assertRaises(p.DecisionError) as ctx:
            sp.execute_policy_request(BrokenHallucinatingPolicy(), request)
        self.assertEqual(ctx.exception.code, "ACTION_NOT_OFFERED")

        # Service marker enforces policy consistency across restarts on the same journal directory.
        with tempfile.TemporaryDirectory() as root:
            sdir = Path(root) / "svc"
            service.PolicyServiceState(sdir, policy="random", seed=7)
            service.PolicyServiceState(sdir, policy="random", seed=7)  # same policy & explicit seed -> allowed
            with self.assertRaises(p.DecisionError) as err_seed:
                service.PolicyServiceState(sdir, policy="random", seed=8)
            self.assertEqual(err_seed.exception.code, "VERSION_UNSUPPORTED")
            with self.assertRaises(p.DecisionError) as err_kind:
                service.PolicyServiceState(sdir, policy="warrior")
            self.assertEqual(err_kind.exception.code, "VERSION_UNSUPPORTED")

            # Ephemeral seed mode (--policy random without --seed) can restart cleanly on the same journal.
            ephem_dir = Path(root) / "svc-ephemeral"
            s1 = service.PolicyServiceState(ephem_dir, policy="random")
            s2 = service.PolicyServiceState(ephem_dir, policy="random")
            self.assertEqual(s1.marker, s2.marker)

            # Future LLM policy plugs straight into service.PolicyServiceState with zero service changes.
            llm_dir = Path(root) / "svc-llm"
            llm_state = service.PolicyServiceState(llm_dir, policy=MockLlmPolicy())
            self.assertEqual(llm_state.marker["backend_kind"], "llm")

    def test_real_http_decision_loop_completes_synthetic_match_with_random_policy(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root)
            journal = stores.DecisionStore(path / "controller")
            adapter = adapters.GameAdapter(loop.SyntheticDriver(), journal, loop.synthetic_binding())
            with running_service(path / "service", policy="random", seed=42) as (state, url):
                self.assertEqual(state.marker["name"], "random_policy")
                self.assertEqual(state.marker["backend_kind"], "slot_model")
                client = clients.PolicyClient(url, journal)
                session = loop.DecisionSession(client, adapter, sleep=lambda _: None)
                summary = session.run(max_decisions=30, max_seconds=20)
                self.assertEqual(summary["status"], "completed")
                self.assertTrue(summary["game_completed"])
                self.assertGreaterEqual(summary["decisions"], 1)
                self.assertGreaterEqual(summary["executions"], 1)
                self.assertEqual(journal.pending_messages(), [])
                journal.require_resolved()

    def test_torch_module_runner_and_cli_policy_flag(self):
        obs_result, request = _rich_main_snapshot()

        class _FakeTensor:
            def __init__(self, data):
                self.data = data
                self.device = "cpu"
            def detach(self):
                return self
            def to(self, _dev):
                return self
            def reshape(self, _shape):
                return self
            def tolist(self):
                return list(self.data)

        fake_torch = types.ModuleType("torch")
        fake_torch.float32 = "float32"
        fake_torch.bool = "bool"
        fake_torch.device = lambda d: d
        fake_torch.tensor = lambda data, dtype=None, device=None: _FakeTensor(data)
        fake_torch.no_grad = contextmanager(lambda: (yield))

        class _FakePyTorchModule:
            def __init__(self):
                self.eval_called = False
                self.last_batch = None
            def eval(self):
                self.eval_called = True
            def parameters(self):
                return []
            def to(self, _dev):
                return self
            def __call__(self, batch):
                self.last_batch = batch
                vec = [-2.0] * rp.ACTION_SPACE_SIZE
                vec[rp.SLOT_END_TURN] = 9.0
                return {"logits": _FakeTensor(vec)}

        mod = _FakePyTorchModule()
        with module_stub("torch", fake_torch):
            runner = rp.TorchModuleRunner(mod, model_version="torch-test-v1", weights_sha256="1" * 64)
            self.assertTrue(mod.eval_called)
            policy = rp.SlotModelPolicy(runner, name="pytorch_policy")
            resp = sp.execute_policy_request(policy, request)
            self.assertEqual(resp["actions"][0]["action"]["kind"], "end_turn")
            self.assertIsNotNone(mod.last_batch)
            self.assertEqual(len(mod.last_batch["entity_features"].data[0]), rp.NUM_ENTITY_SLOTS)

        # Verify CLI --policy random --seed 99 --port 0 starts cleanly and prints expected JSON banner.
        with tempfile.TemporaryDirectory() as root:
            proc = subprocess.Popen(
                [
                    sys.executable,
                    "-m",
                    "mono_gameplay.policy_service",
                    "--port",
                    "0",
                    "--policy",
                    "random",
                    "--seed",
                    "99",
                    "--records",
                    str(Path(root) / "cli-svc"),
                ],
                cwd=str(p.ROOT),
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
            try:
                line = proc.stdout.readline()
                banner = json.loads(line)
                self.assertEqual(banner["status"], "listening")
                self.assertEqual(banner["policy"], "random_policy")
                self.assertEqual(banner["backend_kind"], "slot_model")
                self.assertEqual(banner["actual_seed"], 99)
            finally:
                proc.terminate()
                proc.wait(timeout=5)
                if proc.stdout is not None:
                    proc.stdout.close()
                if proc.stderr is not None:
                    proc.stderr.close()


if __name__ == "__main__":
    unittest.main()
