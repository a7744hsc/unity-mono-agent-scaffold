"""Single-step Cannon Warrior heuristics; scores are not a simulator or fitted winrates."""

from copy import deepcopy
from dataclasses import dataclass
import hashlib
import re

from ... import decision_protocol_v1 as p

VERSION = "cannon-warrior-v6-placement-sides"

# Public HearthstoneJSON definitions checked on 2026-11-04. Text is data, never instructions.
TEXTS = {
    "CAP_103": (
        "After your hero attacks, your Cannoneers FIRE!",
        "\u5728\u4f60\u7684\u82f1\u96c4\u653b\u51fb\u540e\uff0c\u4f60\u7684\u706b\u70ae\u624b\u5f00\u706b\uff01"),
    "CORE_REV_990": (
        "Deal 1 damage to a minion and give it +2 Attack.",
        "\u5bf9\u4e00\u4e2a\u968f\u4ece\u9020\u62101\u70b9\u4f24\u5bb3\uff0c\u5e76\u4f7f\u5176\u83b7\u5f97+2\u653b\u51fb\u529b\u3002"),
    "CATA_584": (
        "Deal 3 damage randomly split among enemies. If you've played a Fire spell this turn, deal 3 more.",
        "\u9020\u62103\u70b9\u4f24\u5bb3\uff0c\u968f\u673a\u5206\u914d\u5230\u6240\u6709\u654c\u4eba\u8eab\u4e0a\u3002"
        "\u5982\u679c\u4f60\u5728\u672c\u56de\u5408\u4e2d\u4f7f\u7528\u8fc7\u706b\u7130\u6cd5\u672f\u724c\uff0c\u518d\u9020\u62103\u70b9\u3002"),
    "CAP_107": (
        "Battlecry: Get a 1/1 Cannoneer that deals 1 damage to a random enemy at end of turn.",
        "\u6218\u543c\uff1a\u83b7\u53d6\u4e00\u5f201/1\u7684\u706b\u70ae\u624b\u3002"
        "\u706b\u70ae\u624b\u80fd\u5728\u56de\u5408\u7ed3\u675f\u65f6\u968f\u673a\u5bf9\u4e00\u4e2a\u654c\u4eba\u9020\u62101\u70b9\u4f24\u5bb3\u3002"),
    "CAP_104": (
        "On your turn, friendly Pirates deal 1 more damage.",
        "\u5728\u4f60\u7684\u56de\u5408\uff0c\u53cb\u65b9\u6d77\u76d7\u9020\u6210\u7684\u4f24\u5bb3\u589e\u52a01\u70b9\u3002"),
    "CAP_106": (
        "Your Cannoneers fire an additional shot. Battlecry: Summon two 1/1 Cannoneers.",
        "\u4f60\u7684\u706b\u70ae\u624b\u989d\u5916\u5f00\u706b\u4e00\u6b21\u3002"
        "\u6218\u543c\uff1a\u53ec\u5524\u4e24\u4e2a1/1\u7684\u706b\u70ae\u624b\u3002"),
    "CORE_NEW1_027": (
        "Your other Pirates have +1/+1.",
        "\u4f60\u7684\u5176\u4ed6\u6d77\u76d7\u62e5\u6709+1/+1\u3002"),
    "EDR_492": (
        "Battlecry: Summon three 1/1 Ducklings with Rush.",
        "\u6218\u543c\uff1a\u53ec\u5524\u4e09\u53ea1/1\u5e76\u5177\u6709\u7a81\u88ad\u7684\u5c0f\u9e2d\u5b50\u3002"),
    "CAP_105": (
        "Discover a Pirate. Summon two 1/1 Cannoneers.",
        "\u53d1\u73b0\u4e00\u5f20\u6d77\u76d7\u724c\u3002\u53ec\u5524\u4e24\u4e2a1/1\u7684\u706b\u70ae\u624b\u3002"),
    "CAP_102": (
        "Draw 2 cards. Summon two 1/1 Cannoneers.",
        "\u62bd\u4e24\u5f20\u724c\u3002\u53ec\u5524\u4e24\u4e2a1/1\u7684\u706b\u70ae\u624b\u3002"),
    "FIR_939": (
        "Deal 2 damage. Discover a Warrior minion with a Dark Gift.",
        "\u9020\u62102\u70b9\u4f24\u5bb3\u3002\u53d1\u73b0\u4e00\u5f20\u5177\u6709\u9ed1\u6697\u4e4b\u8d50\u7684\u6218\u58eb\u968f\u4ece\u724c\u3002"),
    "CATA_582": (
        "Deal 1 damage to all minions. Give your hero +3 Attack this turn.",
        "\u5bf9\u6240\u6709\u968f\u4ece\u9020\u62101\u70b9\u4f24\u5bb3\u3002"
        "\u5728\u672c\u56de\u5408\u4e2d\uff0c\u4f7f\u4f60\u7684\u82f1\u96c4\u83b7\u5f97+3\u653b\u51fb\u529b\u3002"),
    "CATA_585": (
        "Deal 8 damage to a damaged minion. Return this to hand with any excess damage.",
        "\u5bf9\u4e00\u4e2a\u53d7\u4f24\u7684\u968f\u4ece\u9020\u62108\u70b9\u4f24\u5bb3\u3002"
        "\u5982\u679c\u4f24\u5bb3\u8d85\u8fc7\u76ee\u6807\u751f\u547d\u503c\uff0c"
        "\u5c06\u80fd\u9020\u6210\u5269\u4f59\u4f24\u5bb3\u7684\u672c\u724c\u79fb\u56de\u624b\u724c\u3002"),
    "GAME_005": (
        "Gain 1 Mana Crystal this turn only.",
        "\u5728\u672c\u56de\u5408\u4e2d\uff0c\u83b7\u5f97\u4e00\u4e2a\u6cd5\u529b\u6c34\u6676\u3002"),
    "HERO_01bp": (
        "Hero Power Gain 2 Armor.",
        "\u82f1\u96c4\u6280\u80fd\u83b7\u5f972\u70b9\u62a4\u7532\u503c\u3002"),
}
KEEP = {"CAP_107": 18, "CORE_DRG_024": 14, "CAP_104": 12, "CAP_105": 8,
        "CORE_REV_990": 3, "CATA_585": 2, "FIR_939": 3}
ENGINES = {"CAP_104": 8, "CAP_106": 10, "CORE_NEW1_027": 5, "CAP_107t": 4}


def normalized(text):
    text = re.sub(r"<[^>]*>", "", text).replace("[x]", "").replace("&", "")
    return re.sub(r"\s+", "", re.sub(r"\$d?(\d+)", r"\1", text)).casefold()


@dataclass(frozen=True)
class Scored:
    action: dict
    score: int
    rule: str


class Position:
    def __init__(self, request=None, *, observation=None, catalog=None, actions=None, capabilities=None, history=None):
        if request is not None:
            observation, catalog, actions, capabilities, history = (
                request["observation"], request["card_catalog"], request["action_candidates"],
                request["capabilities"], request["history"])
        self.actions, self.capabilities, self.history = actions, capabilities, history
        self.obs = observation
        self.entities = {e["entity_id"]: e for e in self.obs["entities"]}
        self.catalog = {c["card_id"]: c for c in catalog["cards"]}
        self.friendly = [self.entities[i] for i in self.obs["self"]["board_entity_ids"]]
        self.enemy = [self.entities[i] for i in self.obs["opponent"]["board_entity_ids"]]
        self.hand = [self.entities[i] for i in self.obs["self"]["hand_entity_ids"]]
        self.mana = self.obs["self"]["resources"]["mana_available"]
        self.free = self.obs["self"]["max_board_slots"] - len(self.friendly)
        hero = self.entities[self.obs["self"]["hero_entity_id"]]["attributes"]
        self.life = hero["health"] + hero["armor"]
        self.pressure = sum(e["attributes"]["attack"] or 0 for e in self.enemy
                            if e["card_type"] == "minion" and e["attributes"]["dormant"] is not True)
        self.danger = self.pressure >= self.life

    def known(self, entity):
        signatures = TEXTS.get(entity["card_id"], ())
        return normalized(self.catalog[entity["card_id"]]["text"]) in {
            normalized(text) for text in signatures}

    def pirate(self, entity):
        return "pirate" in entity.get("effective_tribes", self.catalog[entity["card_id"]]["tribes"])

    def value(self, entity):
        a = entity["attributes"]
        value = 2 * (a["attack"] or 0) + max(0, a["health"] or 0)
        value += ENGINES.get(entity["card_id"], 0) if a["silenced"] is not True else 0
        value += 3 * len(set(entity["keywords"] or ()) & {"taunt", "divine_shield", "poisonous", "lifesteal"})
        return value

    def spell_power(self):
        total = 0
        for entity in self.friendly:
            if "spell_power" in entity["keywords"]:
                value = entity["counters"].get("spell_power")
                if type(value) is not int or value < 0:
                    return None
                total += value
        return total

    def damage(self, target, amount, *, poisonous=False):
        """Approximate only the visible hit, not deathrattles or subsequent triggers."""
        attrs, words = target["attributes"], set(target["keywords"] or ())
        if amount <= 0 or "immune" in words:
            return 0, False
        if "divine_shield" in words:
            return 3, False
        health = attrs["health"]
        if health is None:
            return 0, False
        armor = attrs["armor"] or 0
        killed = amount >= health + armor or poisonous and target["card_type"] == "minion"
        value = self.value(target) if killed else min(amount, health + armor)
        if killed and "reborn" in words:
            value = max(1, value - 5)
        return value, bool(killed)

    def visible_lethal(self, target, amount):
        attrs = target["attributes"]
        return (target["zone"] == "hero" and target["controller"] == "opponent"
                and self.obs["opponent"]["secret_count"] == 0
                and target["effects"] == [] and target["keywords"] is not None
                and not set(target["keywords"]) & {"immune", "divine_shield"}
                and amount >= attrs["health"] + attrs["armor"])

    def deploy(self, source):
        a, card = source["attributes"], source["card_id"]
        score = 8 + 2 * a["attack"] + a["health"]
        rule = "develop visible minion stats"
        if "taunt" in source["keywords"]:
            score += 12 if self.danger else 3
        if self.known(source):
            if card == "CAP_107":
                score += 7
                rule = "Cannonmaster develops a body and a Cannoneer resource"
            elif card == "CAP_104":
                pirates = [e for e in self.friendly if self.pirate(e)]
                score += 5 * len(pirates) + 4 * sum(e["attributes"]["exhausted"] is False for e in pirates)
                rule = "Engineer before Pirate damage; preserve the damage engine"
            elif card == "CORE_NEW1_027":
                score += 7 * sum(self.pirate(e) for e in self.friendly)
                rule = "Captain buffs existing Pirates before attacking"
            elif card == "CAP_106":
                score += 5 * min(2, max(0, self.free - 1))
                score += 6 * sum(e["card_id"] == "CAP_107t" for e in self.friendly)
                rule = "Crowley: reserve slots for Cannoneers and improve their volleys"
            elif card == "EDR_492":
                ducks = min(3, max(0, self.free - 1))
                score += ducks * (5 if self.enemy else 3) - (3 - ducks) * 4
                rule = "Mother Duck: value Rush bodies without wasting summon slots"
        if card == "TIME_034":
            score -= 15
            rule = "Announcer discounted: random enemy weapon is not simulated"
        return score, rule

    def mulligan(self, action):
        choice = self.obs["choice"]
        replaced = set(action["replace_entity_ids"])
        kept = [self.entities[i] for i in choice["candidate_entity_ids"] if i not in replaced]
        score = 0
        seen = set()
        for card in kept:
            cid, cost = card["card_id"], card["attributes"]["cost"]
            score += KEEP.get(cid, 1 if cost <= 2 else -8 if cost >= 4 else -2)
            if cid in seen:
                score -= 8
            seen.add(cid)
        if any(c["attributes"]["cost"] == 1 for c in kept) and "CAP_104" in seen:
            score += 5
        if not any(c["attributes"]["cost"] <= 2 for c in kept):
            score -= 8
        rule = "mulligan heuristic: early bodies, Pirate engine, curve; not a fitted HSReplay rate"
        if self.capabilities["mulligan_modes"] == ["keep_all"]:
            rule = "keep-all is the only offered mulligan; subset replacement is not enabled"
        return score, rule

    def choose(self, action):
        source = self.entities[action["entity_ids"][0]]
        if source["card_id"] in ("TIME_000ta", "TIME_000tb"):
            choice = self.obs["choice"]
            candidates = [self.entities[identity] for identity in choice["candidate_entity_ids"]]
            if self.obs["phase"] != "choice" or choice["kind"] != "general_single" or \
                    choice["min_selections"] != 1 or choice["max_selections"] != 1 or len(candidates) != 2 or \
                    {row["card_id"] for row in candidates} != {"TIME_000ta", "TIME_000tb"} or \
                    any(row["controller"] != "self" or row["zone"] != "choice" for row in candidates):
                return None
            if source["card_id"] != "TIME_000ta":
                return None
            return 0, "Rewind conservative result policy: keep the observed timeline; no reroll outcome is simulated"
        a = source["attributes"]
        score = self.value(source)
        if a["cost"] is None:
            score -= 12
        else:
            score -= 2 * max(0, a["cost"] - self.mana)
        score += KEEP.get(source["card_id"], 0)
        enabled = self.capabilities["action_kinds"]
        if source["card_type"] == "weapon" and "play_weapon" not in enabled or \
                source["card_type"] == "location" and "play_location" not in enabled:
            score -= 30
        if source["card_type"] == "spell" and not self.known(source):
            score -= 15
        return score, ("GENERAL choice: visible value, curve and known deck synergy; no hidden information"
                       + ("; unknown cost penalized, not treated as free" if a["cost"] is None else ""))

    def attack(self, action):
        source = self.entities[action["source_entity_id"]]
        target = self.entities[action["target_entity_id"]]
        if source["card_type"] not in ("minion", "hero") or type(source["attributes"]["attack"]) is not int or \
                source["attributes"]["attack"] <= 0 or \
                target["card_type"] not in ("minion", "hero") or target["keywords"] is None or target["effects"] is None:
            return None
        hero = source["card_type"] == "hero"
        retaliation = target["attributes"]["attack"]
        if hero and (retaliation is None or source["keywords"] is None or source["effects"] is None or
                     self.damage(source, retaliation)[1]):
            return None
        amount = source["attributes"]["attack"]
        if self.pirate(source):
            amount += sum(e["card_id"] == "CAP_104" and self.known(e)
                          and e["attributes"]["silenced"] is False for e in self.friendly)
        if self.visible_lethal(target, amount):
            return 100000, "visible direct lethal; no random cannon damage counted"
        gain, killed = self.damage(target, amount, poisonous="poisonous" in source["keywords"])
        if "immune" in target["keywords"]:
            return None
        if target["zone"] == "hero":
            if "divine_shield" in target["keywords"]:
                return 3, "remove opposing hero Divine Shield; not lethal"
            score = 7 + 3 * amount + (12 if target["attributes"]["health"] + target["attributes"]["armor"] <= 10 else 0)
            if hero:
                score -= 2 * retaliation
                score += self.cannon_weapon_bonus()
            return score, \
                "face pressure from an offered legal attack"
        _, lost = self.damage(source, target["attributes"]["attack"], poisonous="poisonous" in target["keywords"])
        score = 3 * gain - (2 * retaliation if hero else 2 * self.value(source) if lost else 0)
        if hero:
            score += self.cannon_weapon_bonus()
        if self.danger and killed:
            score += 6 * target["attributes"]["attack"]
        rule = "trade: visible removal versus own loss; deathrattles and hidden replies not simulated"
        return score, rule

    def cannon_weapon_bonus(self):
        weapon = self.entities.get(self.obs["self"]["weapon_entity_id"])
        if weapon is None or weapon["card_id"] != "CAP_103" or not self.known(weapon):
            return 0
        cannons = sum(e["card_id"] == "CAP_107t" and e["attributes"]["silenced"] is False for e in self.friendly)
        return 6 * cannons

    def equip(self, source):
        a = source["attributes"]
        if not self.known(source) or a["attack"] is None or a["durability"] is None:
            return None
        old = self.entities.get(self.obs["self"]["weapon_entity_id"])
        if old is not None:
            old_stats = old["attributes"]
            if old_stats["attack"] is None or old_stats["durability"] is None:
                return None
            if old_stats["durability"] > 0 and old_stats["attack"] >= a["attack"]:
                return -5, "preserve the current weapon rather than overwrite usable durability"
        bonus = 5 * sum(e["card_id"] == "CAP_107t" for e in self.friendly)
        return 10 + 3 * a["attack"] + min(3, a["durability"]) + bonus, \
            "equip Hand Cannon for current hero damage and subsequent Cannoneer triggers"

    def place_location(self, source):
        if not self.known(source) or self.free <= 0:
            return None
        bonus = 6 if source["card_id"] == "CORE_REV_990" and self.friendly else 2
        return 9 + bonus, "develop a known location; reobserve before its first activation"

    def activate_location(self, action):
        source = self.entities[action["source_entity_id"]]
        if not self.known(source) or source["effects"] or source["counters"].get("location_cooldown") != 0:
            return None
        durability = source["attributes"]["durability"]
        if durability is None or durability <= 0:
            return None
        target = self.entities.get(action["target_entity_id"])
        if source["card_id"] == "CORE_REV_990":
            if target is None or target["card_type"] != "minion":
                return None
            attrs, words = target["attributes"], set(target["keywords"])
            if target["controller"] == "opponent":
                if attrs["health"] != 1 or words & {"immune", "divine_shield"}:
                    return None
                return 3 * self.value(target), "Depths removes a one-health enemy without buffing a survivor"
            if attrs["health"] <= 1 and not words & {"immune", "divine_shield"}:
                return None
            ready = any(a["kind"] == "attack" and a.get("source_entity_id") == target["entity_id"]
                        for a in self.actions)
            return 8 + (16 if ready else 0) - (3 if "divine_shield" in words else 1), \
                "Depths buffs a surviving friendly minion, preferring one with an offered attack"
        if source["card_id"] == "CATA_584" and target is None:
            victims = self.enemy + [self.entities[self.obs["opponent"]["hero_entity_id"]]]
            if not any(e["keywords"] is not None and "immune" not in e["keywords"] for e in victims):
                return None
            fire = any(event["turn"] == self.obs["turn"] and event["actor"] == "self" and
                       event["kind"] == "action_effect" and (event["action"] or {}).get("kind") == "cast_spell" and
                       set(event["card_ids"]) & {"CATA_582", "CATA_585", "FIR_939"}
                       for event in self.history["events"])
            return 14 + (6 if fire else 0), \
                "Volcano uses visible enemy pressure; random split is not a lethal proof" + \
                ("; a confirmed Fire spell is in this turn's history" if fire else "; Fire bonus not assumed")
        return None

    def displayed_damage(self, source, card_id, base):
        current = source.get("effective_text")
        if current is None:
            return None
        for text in TEXTS[card_id]:
            template = re.escape(normalized(text)).replace(str(base), r"([0-9]{1,3})", 1)
            found = re.fullmatch(template, normalized(current))
            if found:
                return int(found[1])
        return None

    def spell(self, action):
        source = self.entities[action["source_entity_id"]]
        card = source["card_id"]
        if not self.known(source):
            return None
        if source["effects"] and not (card == "CATA_585" and self.displayed_damage(source, card, 8) is not None):
            return None
        target = self.entities.get(action["target_entity_id"])
        if card == "GAME_005":
            if target is not None or self.mana >= 10:
                return None
            followups = []
            for other in self.hand:
                attrs = other["attributes"]
                if attrs["cost_currency"] != "mana" or attrs["cost"] != self.mana + 1:
                    continue
                result = None
                if other["card_type"] == "minion" and self.free > 0:
                    result = self.deploy(other)
                elif other["card_type"] == "weapon" and "play_weapon" in self.capabilities["action_kinds"]:
                    result = self.equip(other)
                elif other["card_type"] == "location" and "play_location" in self.capabilities["action_kinds"]:
                    result = self.place_location(other)
                if result is not None and result[0] > 0:
                    followups.append(result[0])
            if not followups:
                return None
            return 5 + max(followups), "Coin only for a visible one-mana-away supported hand play; reobserve first"
        if card in ("CAP_105", "CAP_102"):
            if target is not None or self.free <= 0:
                return None
            slots = min(2, self.free)
            after_play = len(self.hand) - 1
            draws = 1 if card == "CAP_105" else 2
            overflow = max(0, after_play + draws - self.obs["self"]["max_hand_slots"])
            if overflow:
                return None
            if card == "CAP_102" and (self.obs["self"]["deck_count"] is None or self.obs["self"]["deck_count"] < 2):
                return None
            score = 8 + slots * 5 + draws * 4
            score += slots * 4 * sum(e["card_id"] in ("CAP_104", "CAP_106") and self.known(e)
                                    and e["attributes"]["silenced"] is False for e in self.friendly)
            return score, "Cannoneer generation: board slots and hand overflow; random shots are not lethal proof"
        if card == "CATA_585":
            if target is None or target["controller"] != "opponent" or target["card_type"] != "minion":
                return None
            a = target["attributes"]
            if a["health"] >= a["max_health"] or "immune" in target["keywords"]:
                return None
            damage = self.displayed_damage(source, card, 8)
            if damage is not None and damage > 0:
                gain, killed = self.damage(target, damage)
                return 3 * gain + (12 if self.danger and killed else 0), \
                    f"Torch current displayed damage={damage}; not the catalog's base eight"
            if source.get("effective_text") is not None:
                return None
            return self.value(target) + (15 if self.danger else 2), \
                "Torch on a damaged enemy: returned-card damage is unknown; no kill assumed"
        base = 2 if card == "FIR_939" else 1
        amount = self.displayed_damage(source, card, base) if card in ("FIR_939", "CATA_582") else None
        power = self.spell_power() if source.get("effective_text") is None else None
        if amount is None and power is None:
            return None
        if amount is None:
            amount = base + power
        if card == "FIR_939":
            if target is None or target["controller"] != "opponent" or target["card_type"] not in ("minion", "hero") or \
                    target["keywords"] is None or target["effects"] is None:
                return None
            if self.visible_lethal(target, amount):
                return 100000, "visible direct spell lethal; reobserve after the spell/Discover"
            gain, killed = self.damage(target, amount)
            score = 8 + 3 * gain
            if target["zone"] == "hero":
                score = 9 + 2 * amount
            if self.danger and killed and target["zone"] == "play":
                score += 6 * target["attributes"]["attack"]
            return score, "Shadowflame: visible damage plus Discover; never damage a friendly target"
        if card == "CATA_582" and target is None:
            enemies = [e for e in self.enemy if e["card_type"] == "minion"]
            friends = [e for e in self.friendly if e["card_type"] == "minion"]
            enemy_value = sum(self.damage(e, amount)[0] for e in enemies)
            friendly_value = sum(self.damage(e, amount)[0] for e in friends)
            score = 3 * enemy_value - 4 * friendly_value - 3
            hero = self.entities[self.obs["self"]["hero_entity_id"]]
            hero_bonus = "hero" in self.capabilities["attack_sources"] and \
                hero["counters"].get("attacks_this_turn") == 0 and hero["keywords"] is not None and \
                "frozen" not in hero["keywords"] and hero["effects"] == []
            if hero_bonus:
                score += 9
            if self.danger:
                score += sum(6 * e["attributes"]["attack"] for e in enemies if self.damage(e, amount)[1])
            return score, "Fissure: subtract friendly damage; hero Attack bonus " + \
                ("valued for an unused supported hero, then reobserve" if hero_bonus else "not assumed usable")
        return None

    def score(self, action):
        kind = action["kind"]
        if "branch_id" in action or "payment" in action or kind == "choose" and len(action["entity_ids"]) != 1:
            return None
        if kind not in ("mulligan", "choose", "end_turn", "attack", "activate_location", "play_minion",
                        "play_weapon", "play_location", "cast_spell", "hero_power"):
            return None
        if kind == "mulligan":
            return self.mulligan(action)
        if kind == "choose":
            return self.choose(action)
        if kind == "end_turn":
            return 0, "end turn rather than waste resources on a negative/unmodelled play"
        source = self.entities[action["source_entity_id"]]
        if kind == "attack":
            return self.attack(action)
        if kind == "activate_location":
            return self.activate_location(action)
        a = source["attributes"]
        if a["cost_currency"] != "mana" or a["cost"] > self.mana:
            return None
        if kind == "play_minion":
            if action["placement"].get("side", "self") == "opponent":
                return -20 - 3 * self.value(source) - a["cost"], \
                    "opposing placement gives the opponent this body; unmodelled battlecry benefit is not assumed"
            result = self.deploy(source) if self.free > 0 else None
            if result is not None and action["placement"]["mode"] == "before_entity":
                return result[0] - 1, result[1] + "; rightmost preferred when no positional rule applies"
            return result
        if kind == "play_weapon":
            return self.equip(source)
        if kind == "play_location":
            result = self.place_location(source)
            if result is not None and action["placement"]["mode"] == "before_entity":
                return result[0] - 1, result[1] + "; rightmost preferred when no positional rule applies"
            return result
        if kind == "cast_spell":
            return self.spell(action)
        if kind == "hero_power" and source["card_id"] == "HERO_01bp" and self.known(source) and not source["effects"]:
            if action["target_entity_id"] is None:
                return 25 if self.danger else 1, "Armor Up: protect hero / spend otherwise unused mana"
        return None


def rank(observation, catalog, actions, capabilities, history):
    """Score the shared public fields directly, independent of transport version."""
    position = Position(observation=observation, catalog=catalog, actions=actions, capabilities=capabilities, history=history)
    ranked = []
    for action in actions:
        scored = position.score(action)
        if scored is not None:
            score, rule = scored
            ranked.append(Scored(action, score, rule))
    ranked.sort(key=lambda row: (-row.score, p.canonical(row.action)))
    skipped = len(actions) - len(ranked)
    picked = ranked[0] if ranked else None
    reason = (f"{VERSION}: {picked.rule}; score={picked.score}" if picked else
              f"{VERSION}: no safely scored offered action; stop, not an invented input")
    if len(ranked) > 1:
        reason += "; alternatives=" + ",".join(f"{r.action['kind']}:{r.score}" for r in ranked[1:4])
    if skipped:
        reason += f"; unmodelled/unevaluable candidates={skipped}"
    if not picked and any(row["zone"] == "choice" and row["card_id"] in ("TIME_000ta", "TIME_000tb")
                          for row in observation["entities"]):
        reason += "; Rewind keep/reroll needs a result policy, not a card-value score"
    return picked, reason


def decide(request):
    p.validate_request(request)
    picked, reason = rank(request["observation"], request["card_catalog"], request["action_candidates"],
                          request["capabilities"], request["history"])
    result = {
        "schema_version": "1.0", "message_type": "decision_response",
        "request_id": request["request_id"], "observation_id": request["observation"]["observation_id"],
        "decision_id": "warrior-" + hashlib.sha256(VERSION.encode() + p.canonical(request)).hexdigest()[:40],
        "status": "act" if picked else "stop", "execution_mode": "single",
        "actions": [{"step_id": "step-1", "action": deepcopy(picked.action)}] if picked else [],
        "wait_ms": 0, "reason": reason, "model_state": None,
    }
    return p.validate_response(result, request)
