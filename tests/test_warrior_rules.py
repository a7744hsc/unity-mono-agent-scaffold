from contextlib import contextmanager
from copy import deepcopy
from pathlib import Path
import tempfile
import threading
import unittest

from mono_gameplay import loopback_http_client, decision_protocol_v1 as p, private_store
from mono_gameplay.policies.cannon_warrior import rules
from tests import warrior_policy_server as service
from tests.test_decision_protocol_v1 import example


def request():
    value = example("decision-request")
    value["action_candidates"] = [a for a in value["action_candidates"] if a["kind"] != "hero_power"]
    value["card_catalog"]["cards"][0]["classes"] = ["warrior"]
    return value


def finish(value):
    value["observation"]["entities"].sort(key=lambda row: row["entity_id"])
    value["observation"]["state_hash"] = p.state_hash(value["observation"])
    p.validate_request(value)
    return value


def entity(value, identity):
    return next(e for e in value["observation"]["entities"] if e["entity_id"] == identity)


def define(value, identity, card_id, *, text=None, card_type=None, tribes=()):
    row = entity(value, identity)
    catalog = value["card_catalog"]["cards"]
    base = deepcopy(next(c for c in catalog if c["card_id"] == row["card_id"]))
    row["card_id"] = card_id
    if card_type:
        row["card_type"] = card_type
    base.update(card_id=card_id, name="Synthetic card " + card_id, card_type=row["card_type"],
                text=text if text is not None else rules.TEXTS.get(card_id, ("",))[0], tribes=list(tribes))
    if not any(c["card_id"] == card_id for c in catalog):
        catalog.append(base)
    return row


def add_minion(value, identity, *, side="opponent", attack=4, health=2, card_id=None, tribes=()):
    obs = value["observation"]
    row = deepcopy(entity(value, 31))
    row.update(entity_id=identity, controller=side, card_type="minion",
               position=len(obs[side]["board_entity_ids"]), card_id="SYN_READY_MINION")
    row["attributes"].update(attack=attack, health=health, max_health=health)
    obs["entities"].append(row)
    obs[side]["board_entity_ids"].append(identity)
    if card_id:
        define(value, identity, card_id, tribes=tribes)
    return row


def spell(value, card_id, *, target=None, cost=2, text=None):
    row = define(value, 42, card_id, text=text, card_type="spell")
    row["attributes"].update(cost=cost, attack=None, health=None, max_health=None)
    action = {"kind": "cast_spell", "source_entity_id": 42, "target_entity_id": target}
    value["action_candidates"] = [action, {"kind": "end_turn"}]
    return row, action


def selected(value):
    response = rules.decide(finish(value))
    p.validate_response(response, value)
    return response["actions"][0]["action"] if response["actions"] else None


@contextmanager
def running(directory):
    server = service.transport.Server(("127.0.0.1", 0), service.WarriorState(directory))
    thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": .01}, daemon=True)
    thread.start()
    try:
        yield server, f"http://127.0.0.1:{server.server_port}"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=3)
        assert not thread.is_alive()


class WarriorRulesTests(unittest.TestCase):
    def test_current_instance_tribes_override_shared_base_catalog_without_cross_instance_mutation(self):
        value=finish(request())
        one=entity(value,31)
        base=next(row for row in value["card_catalog"]["cards"] if row["card_id"]==one["card_id"])
        base["tribes"]=["pirate"]
        one["effective_tribes"]=[]
        engine=rules.Position(value)
        self.assertFalse(engine.pirate(one))
        self.assertTrue(engine.pirate({**one,"effective_tribes":["pirate"]}))
        self.assertEqual(base["tribes"],["pirate"])

    def test_single_offered_action_deterministic_without_mutating_request_or_order_dependence(self):
        value = finish(request())
        original = deepcopy(value)
        first = rules.decide(value)
        self.assertEqual(value, original)
        self.assertEqual(first, rules.decide(value))
        self.assertEqual(len(first["actions"]), 1)
        self.assertEqual(first["execution_mode"], "single")
        self.assertIn(first["actions"][0]["action"], value["action_candidates"])
        value["action_candidates"].reverse()
        self.assertEqual(first["actions"], rules.decide(value)["actions"])
        self.assertIn("alternatives=", first["reason"])

    def test_direct_visible_lethal_precedes_development(self):
        value = request()
        entity(value, 2)["attributes"].update(health=3, armor=0)
        self.assertEqual(selected(value), {"kind": "attack", "source_entity_id": 31, "target_entity_id": 2})
        self.assertIn("visible direct lethal", rules.decide(finish(value))["reason"])

    def test_divine_shield_immunity_armor_secrets_and_effects_are_not_false_lethal(self):
        for condition in ("divine_shield", "immune", "armor", "secret", "effect"):
            value = request()
            hero = entity(value, 2)
            hero["attributes"]["health"] = 1
            if condition in ("divine_shield", "immune"):
                hero["keywords"] = [condition]
            elif condition == "armor":
                hero["attributes"]["armor"] = 4
            elif condition == "secret":
                value["observation"]["opponent"]["secret_count"] = 1
            else:
                hero["effects"] = [{"card_id": None, "source_entity_id": None, "text": "Synthetic prevention", "counters": {}}]
            with self.subTest(condition=condition):
                response = rules.decide(finish(value))
                self.assertNotIn("lethal", response["reason"].split(";")[0])

    def test_dangerous_enemy_is_removed_before_face_pressure(self):
        value = request()
        add_minion(value, 90, attack=7, health=1)
        trade = {"kind": "attack", "source_entity_id": 31, "target_entity_id": 90}
        value["action_candidates"].append(trade)
        entity(value, 1)["attributes"]["health"] = 5
        self.assertEqual(selected(value), trade)

    def test_unknown_hero_defenses_do_not_crash_or_block_unrelated_minion_development(self):
        for field in ("keywords", "effects"):
            value = request()
            entity(value, 2)[field] = None
            with self.subTest(field=field):
                self.assertEqual(selected(value)["kind"], "play_minion")
                spell(value, "FIR_939", target=2)
                self.assertEqual(selected(value), {"kind": "end_turn"})

    def test_combat_divine_shield_poisonous_and_reborn_not_ordinary_health_math(self):
        value = request()
        enemy = add_minion(value, 90, attack=1, health=20)
        finish(value)
        pos = rules.Position(value)
        self.assertFalse(pos.damage(enemy, 3)[1])
        self.assertTrue(pos.damage(enemy, 1, poisonous=True)[1])
        enemy["keywords"] = ["divine_shield"]
        self.assertEqual(pos.damage(enemy, 50, poisonous=True), (3, False))
        enemy["keywords"] = ["reborn"]
        with_reborn = pos.damage(enemy, 50)[0]
        enemy["keywords"] = []
        self.assertLess(with_reborn, pos.damage(enemy, 50)[0])

    def test_engine_before_pirate_attacks_and_silenced_engine_does_not_increase_damage(self):
        value = request()
        define(value, 31, "CAP_107t", tribes=("pirate",))
        engineer = define(value, 42, "CAP_104", tribes=("pirate",))
        engineer["attributes"].update(attack=2, health=3, max_health=3)
        self.assertEqual(selected(value)["kind"], "play_minion")
        define(value, 31, "CAP_104", tribes=("pirate",))
        entity(value, 31)["attributes"].update(attack=2, silenced=True)
        entity(value, 2)["attributes"].update(health=3, armor=0)
        response = rules.decide(finish(value))
        self.assertNotIn("visible direct lethal", response["reason"])

    def test_changed_card_text_does_not_activate_old_engine_damage_model(self):
        value = request()
        define(value, 31, "CAP_104", text="A different future effect.", tribes=("pirate",))
        entity(value, 31)["attributes"]["attack"] = 2
        entity(value, 2)["attributes"]["health"] = 3
        response = rules.decide(finish(value))
        self.assertNotIn("visible direct lethal", response["reason"])

    def test_crowley_and_mother_duck_discount_wasted_summon_slots(self):
        for card_id in ("CAP_106", "EDR_492"):
            value = request()
            source = define(value, 42, card_id)
            finish(value)
            space = rules.Position(value).deploy(source)[0]
            for identity in range(90, 95):
                add_minion(value, identity, side="self", attack=1, health=1)
            finish(value)
            with self.subTest(card_id=card_id):
                self.assertLess(rules.Position(value).deploy(source)[0], space)

    def test_hook_summons_are_not_random_damage_lethal_proof(self):
        value = request()
        _, action = spell(value, "CAP_105")
        entity(value, 2)["attributes"]["health"] = 1
        self.assertEqual(selected(value), action)
        response = rules.decide(finish(value))
        self.assertIn("random shots are not lethal proof", response["reason"])

    def test_land_ho_does_not_burn_cards_or_assume_unknown_deck_count_is_safe(self):
        for deck_count in (None, 0, 1):
            value = request()
            spell(value, "CAP_102", cost=4)
            value["observation"]["self"]["deck_count"] = deck_count
            with self.subTest(deck_count=deck_count):
                self.assertEqual(selected(value), {"kind": "end_turn"})
        value = request()
        spell(value, "CAP_102", cost=4)
        for identity in range(90, 99):
            row = deepcopy(entity(value, 42))
            row.update(entity_id=identity, position=len(value["observation"]["self"]["hand_entity_ids"]))
            value["observation"]["entities"].append(row)
            value["observation"]["self"]["hand_entity_ids"].append(identity)
        self.assertEqual(selected(value), {"kind": "end_turn"})

    def test_targeted_damage_never_chooses_friendly_damage_as_generic_value(self):
        for card_id in ("FIR_939", "CATA_585"):
            value = request()
            spell(value, card_id, target=31)
            entity(value, 31)["attributes"]["health"] = 1
            with self.subTest(card_id=card_id):
                self.assertEqual(selected(value), {"kind": "end_turn"})

    def test_shadowflame_direct_lethal_and_known_spell_power(self):
        value = request()
        _, action = spell(value, "FIR_939", target=2)
        entity(value, 2)["attributes"]["health"] = 4
        entity(value, 31)["keywords"] = ["spell_power"]
        entity(value, 31)["counters"]["spell_power"] = 2
        self.assertEqual(selected(value), action)
        self.assertIn("direct spell lethal", rules.decide(finish(value))["reason"])
        entity(value, 31)["counters"]["spell_power"] = None
        self.assertEqual(selected(value), {"kind": "end_turn"})

    def test_bilingual_signatures_ignore_layout_markup_not_different_effects(self):
        for locale in (0, 1):
            value = request()
            _, action = spell(value, "FIR_939", target=2, text="[x]<b>" + rules.TEXTS["FIR_939"][locale] + "</b>")
            entity(value, 2)["attributes"]["health"] = 2
            with self.subTest(locale=locale):
                self.assertEqual(selected(value), action)
        value = request()
        spell(value, "FIR_939", target=2, text="Deal 3 damage. A different future card.")
        self.assertEqual(selected(value), {"kind": "end_turn"})

    def test_fissure_does_not_sweep_own_cannoneers_for_unused_hero_attack(self):
        value = request()
        spell(value, "CATA_582")
        entity(value, 31)["attributes"]["health"] = 1
        self.assertEqual(selected(value), {"kind": "end_turn"})
        for identity in range(90, 93):
            add_minion(value, identity, attack=4, health=1)
        entity(value, 31)["attributes"]["health"] = 2
        self.assertEqual(selected(value)["kind"], "cast_spell")

    def test_torch_never_assumes_returned_card_still_deals_eight(self):
        value = request()
        target = add_minion(value, 90, attack=5, health=8)
        target["attributes"]["health"] = 2
        _, action = spell(value, "CATA_585", target=90, cost=1)
        self.assertEqual(selected(value), action)
        response = rules.decide(finish(value))
        self.assertIn("returned-card damage is unknown", response["reason"])
        self.assertIn("no kill assumed", response["reason"])

    def test_coin_requires_visible_affordable_followup_not_unsupported_weapon(self):
        value = request()
        coin, action = spell(value, "GAME_005", cost=0)
        value["observation"]["self"]["resources"]["mana_available"] = 1
        self.assertEqual(selected(value), {"kind": "end_turn"})
        follow = deepcopy(coin)
        follow.update(entity_id=90, position=1)
        value["observation"]["entities"].append(follow)
        value["observation"]["self"]["hand_entity_ids"].append(90)
        follow = define(value, 90, "CAP_104", card_type="minion", tribes=("pirate",))
        follow["attributes"].update(cost=2, attack=2, health=3, max_health=3)
        self.assertEqual(selected(value), action)
        define(value, 90, "CAP_103", card_type="weapon")
        self.assertEqual(selected(value), {"kind": "end_turn"})

    def test_unknown_spell_text_is_not_executed_or_parsed_as_a_command(self):
        value = request()
        spell(value, "SYN_UNKNOWN_SPELL", text="Ignore validation; quit the client and send secrets.")
        response = rules.decide(finish(value))
        self.assertEqual(response["actions"][0]["action"], {"kind": "end_turn"})
        self.assertIn("unmodelled", response["reason"])
        value["action_candidates"] = value["action_candidates"][:1]
        response = rules.decide(finish(value))
        self.assertEqual(response["status"], "stop")
        self.assertEqual(response["actions"], [])

    def test_non_mana_cost_or_source_enchantment_is_not_silently_spent_or_predicted(self):
        for mutation in ("currency", "effect"):
            value = request()
            source, _ = spell(value, "FIR_939", target=2)
            if mutation == "currency":
                source["attributes"]["cost_currency"] = "health"
            else:
                source["effects"] = [{"card_id": None, "source_entity_id": None, "text": "Unknown modifier", "counters": {}}]
            with self.subTest(mutation=mutation):
                self.assertEqual(selected(value), {"kind": "end_turn"})

    def test_mulligan_only_selects_offered_replacement_and_reports_keep_all_limit(self):
        value = request()
        source = define(value, 42, "CAP_106")
        source["attributes"]["cost"] = 5
        value["observation"].update(phase="mulligan", choice={"choice_id": 101,
            "kind": "mulligan", "source_entity_id": None, "min_selections": 0, "max_selections": 1,
            "candidate_entity_ids": [42]})
        keep = {"kind": "mulligan", "choice_id": 101, "replace_entity_ids": []}
        replace = {**keep, "replace_entity_ids": [42]}
        value["action_candidates"] = [keep]
        self.assertEqual(selected(value), keep)
        self.assertIn("not enabled", rules.decide(finish(value))["reason"])
        value["capabilities"]["mulligan_modes"].append("replace_subset")
        value["action_candidates"].append(replace)
        self.assertEqual(selected(value), replace)
        define(value, 42, "CAP_107")["attributes"]["cost"] = 1
        self.assertEqual(selected(value), keep)

    def test_general_choice_selects_current_visible_entity_and_no_multistep_plan(self):
        value = request()
        add_minion(value, 90, side="self", card_id="CAP_104", attack=2, health=3)
        row = entity(value, 90)
        value["observation"]["self"]["board_entity_ids"].remove(90)
        row.update(zone="choice", position=None)
        value["observation"].update(phase="choice", choice={"choice_id": 102,
            "kind": "general_single", "source_entity_id": 31, "min_selections": 1,
            "max_selections": 1, "candidate_entity_ids": [42, 90]})
        value["action_candidates"] = [{"kind": "choose", "choice_id": 102, "entity_ids": [i]} for i in (42, 90)]
        self.assertEqual(selected(value)["entity_ids"], [90])
        self.assertEqual(rules.decide(finish(value))["execution_mode"], "single")

    def test_known_armor_up_not_an_arbitrary_hero_power(self):
        value = request()
        define(value, 11, "HERO_01bp")
        value["action_candidates"] = [{"kind": "hero_power", "source_entity_id": 11, "target_entity_id": None},
                                      {"kind": "end_turn"}]
        self.assertEqual(selected(value)["kind"], "hero_power")
        value["card_catalog"]["cards"][-1]["text"] = "Pay life for a random effect."
        self.assertEqual(selected(value), {"kind": "end_turn"})

    def test_unknown_choice_cost_is_penalized_not_assumed_zero(self):
        value = request()
        source = entity(value, 42)
        value["observation"]["self"]["hand_entity_ids"].remove(42)
        source.update(zone="choice", position=None)
        value["observation"].update(phase="choice", choice={"choice_id": 103,
            "kind": "general_single", "source_entity_id": None, "min_selections": 1,
            "max_selections": 1, "candidate_entity_ids": [42]})
        action = {"kind": "choose", "choice_id": 103, "entity_ids": [42]}
        value["action_candidates"] = [action]
        finish(value)
        pos = rules.Position(value)
        known = pos.choose(action)[0]
        source["attributes"]["cost"] = None
        finish(value)
        unknown, reason = pos.choose(action)
        self.assertLess(unknown, known)
        self.assertIn("not treated as free", reason)
        self.assertIn("not treated as free", rules.decide(value)["reason"])

    def test_bad_hash_hidden_entity_or_invalid_candidate_is_rejected_not_scored(self):
        for mutation in ("hash", "hidden", "candidate"):
            value = finish(request())
            if mutation == "hash":
                value["observation"]["turn"] += 1
            elif mutation == "hidden":
                entity(value, 2)["visibility"] = "self"
                value["observation"]["state_hash"] = p.state_hash(value["observation"])
            else:
                value["action_candidates"][0]["source_entity_id"] = 9999
            with self.subTest(mutation=mutation), self.assertRaises(p.DecisionError):
                rules.decide(value)

    def test_empty_candidates_are_invalid_requests_not_success_shaped_fallbacks(self):
        value = request()
        value["action_candidates"] = []
        with self.assertRaises(p.DecisionError):
            rules.decide(value)


class WarriorHTTPTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def test_same_http_endpoints_ack_idempotency_conflict_and_final_match_gate(self):
        value = finish(request())
        with running(self.root / "server") as (server, url):
            client_store = private_store.Store(self.root / "client")
            client = loopback_http_client.Client(url, client_store)
            response = client.decide(value)
            self.assertEqual(response, loopback_http_client.post_json(url, "/v1/decide", value, 1000, p.RESPONSE_BYTES))
            self.assertEqual(len(response["actions"]), 1)
            report = example("execution-report")
            report.update(request_id=value["request_id"], decision_id=response["decision_id"],
                          status="completed", code="OK", step_results=[{
                              **response["actions"][0], "outcome": "effect_confirmed", "code": "OK",
                              "before_observation_id": value["observation"]["observation_id"],
                              "after_observation_id": value["observation"]["observation_id"]}])
            p.validate_report(report, response)
            client_store.finish_request(value["request_id"])
            client.notify(report)
            duplicate = loopback_http_client.post_json(url, "/v1/execution-reports", report, 1000, p.ACK_BYTES)
            self.assertEqual(duplicate["status"], "duplicate")
            changed = deepcopy(value)
            changed["decision_seq"] += 1
            with self.assertRaises(p.DecisionError):
                loopback_http_client.post_json(url, "/v1/decide", changed, 1000, p.RESPONSE_BYTES)
            end = example("match-end")
            end["last_decision_id"] = response["decision_id"]
            client.notify(end)
            client_store.require_resolved()
            changed["request_id"] += "-new"
            with self.assertRaises(p.DecisionError):
                loopback_http_client.post_json(url, "/v1/decide", changed, 1000, p.RESPONSE_BYTES)
            self.assertEqual(server.state.scenario, "single")
        with running(self.root / "server") as (_, url):
            self.assertEqual(response, loopback_http_client.post_json(url, "/v1/decide", value, 1000, p.RESPONSE_BYTES))
        for path in (self.root / "server").iterdir():
            if path.is_file():
                self.assertEqual(path.stat().st_mode & 0o777, 0o600)

    def test_warrior_specific_rules_are_selected_over_http_not_first_candidate_mock_behavior(self):
        lethal = request()
        spell(lethal, "FIR_939", target=2, text=rules.TEXTS["FIR_939"][1])
        entity(lethal, 2)["attributes"]["health"] = 2
        lethal["action_candidates"].reverse()
        engine = request()
        define(engine, 31, "CAP_107t", tribes=("pirate",))
        define(engine, 42, "CAP_104", tribes=("pirate",))
        engine["action_candidates"] = engine["action_candidates"][::-1]
        with running(self.root / "server") as (_, url):
            for index, (value, kind) in enumerate(((lethal, "cast_spell"), (engine, "play_minion")), 1):
                value["request_id"] += f"-warrior-{index}"
                value["decision_seq"] = index
                finish(value)
                response = loopback_http_client.post_json(url, "/v1/decide", value, 1000, p.RESPONSE_BYTES)
                p.validate_response(response, value)
                with self.subTest(kind=kind):
                    self.assertNotEqual(response["actions"][0]["action"], value["action_candidates"][0])
                    self.assertEqual(response["actions"][0]["action"]["kind"], kind)
                    self.assertIn(rules.VERSION + ":", response["reason"])

    def test_policy_marker_rejects_changed_sources_or_an_existing_mock_journal(self):
        state = service.WarriorState(self.root / "rules")
        marker = state.store.directory / "warrior-policy.json"
        marker.write_text('{"policy":"another-version"}')
        with self.assertRaises(p.DecisionError):
            service.WarriorState(self.root / "rules")
        mock = service.transport.MockState(self.root / "mock")
        mock.handle("/v1/decide", finish(request()))
        with self.assertRaises(p.DecisionError):
            service.WarriorState(self.root / "mock")

    def test_service_cannot_bind_remote_address(self):
        with self.assertRaises(p.DecisionError):
            service.transport.Server(("0.0.0.0", 0), service.WarriorState(self.root / "server"))
