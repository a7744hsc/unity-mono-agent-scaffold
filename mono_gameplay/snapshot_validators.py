"""Pure Python protocol & schema validators for local gameplay interaction snapshots."""

from __future__ import annotations

from copy import deepcopy
import re

from mono_probe.process import ProbeError

CHOSEN_IDENTITY_BASIS = "current_local_packet_and_entity_map"

CHOICE_STATE_FLAGS = (
    "waitingToStart",
    "hasBeenRevealed",
    "hasBeenConcealed",
    "hideChosen",
    "showFromDeck",
    "hideChoiceUI",
    "isSubOptionChoice",
    "isActivatableMinionAbility",
    "isMagicItemDiscover",
    "isShopChoice",
    "isLaunchpadAbility",
)

STARTUP_QUEST_BOOL_FIELDS = frozenset((
    "scene_loaded", "pending", "transitioning", "logged_in", "active_match", "matching",
    "dialog", "other_popup", "active", "ready", "changing", "desired_hidden", "normal_hide_listener_verified",
    "iks_shown", "should_show_iks", "dismiss_available", "all_account_quests", "reward_claim_available", "present",
    "popup_showing", "normal_continuation_verified", "acknowledges_new_as_seen",
    "iks_active", "iks_processing", "iks_callback_verified",
))
STARTUP_QUEST_INT_FIELDS = frozenset(("current_mode", "next_mode", "active_instance_count", "scene_identity"))
STARTUP_QUEST_OPTIONAL_IDS = frozenset(("root_instance_id", "widget_instance_id", "model_identity"))
STARTUP_QUEST_FIELDS = (
    "quest_id", "name", "description", "progress", "quota", "pool", "status", "rewardxp",
    "display_mode", "pool_id", "reward_track_type", "progress_message", "time_until_expiration", "is_chain_quest",
)

MENU_BANNER_BOOL_FIELDS = frozenset((
    "scene_loaded", "pending", "transitioning", "logged_in", "active_match", "matching",
    "dialog", "other_popup", "popup_showing", "present", "active", "ready", "changing", "desired_hidden",
    "normal_listener_verified", "normal_continuation_verified", "dismiss_available", "acknowledges_viewed", "purchase_available",
))
MENU_BANNER_INT_FIELDS = frozenset(("current_mode", "next_mode", "active_instance_count", "scene_identity"))
MENU_BANNER_OPTIONAL_IDS = frozenset(("root_instance_id", "widget_instance_id", "model_identity"))
MENU_BANNER_DETAIL_FIELDS = frozenset((
    "uid", "event_id", "content_type", "layout", "header", "body", "product_id",
    "open_full_shop", "link", "texture_asset_url", "image_texture_present", "page_index", "page_count",
    "modal_model_identity", "shop_model_identity",
))


def validate_method_metadata(row: dict) -> None:
    keys = {
        "entry_index", "invocation_index", "assembly", "mvid", "method_token",
        "declaring_type", "method_name", "return_type", "parameter_types",
        "target_type", "target_is_current_root",
    }
    if (
        type(row) is not dict
        or set(row) != keys
        or any(type(row[key]) is not int for key in ("entry_index", "invocation_index"))
        or not 0 <= row["entry_index"] < 32
        or not 0 <= row["invocation_index"] < 16
        or any(
            type(row[key]) is not str or not row[key] or len(row[key]) > 512
            for key in ("assembly", "mvid", "method_token", "declaring_type", "method_name", "return_type")
        )
        or re.fullmatch("0x06[0-9A-F]{6}", row["method_token"]) is None
        or type(row["target_is_current_root"]) is not bool
        or (row["target_type"] is not None and (type(row["target_type"]) is not str or len(row["target_type"]) > 512))
        or type(row["parameter_types"]) is not list
        or len(row["parameter_types"]) > 16
        or any(type(item) is not str or not item or len(item) > 512 for item in row["parameter_types"])
    ):
        raise ProbeError("menu_listener_protocol", "Invalid exact native callback metadata.")


def validate_listeners(value: dict) -> None:
    if type(value) is not dict or set(value) != {"status", "reason", "source_count", "callbacks"}:
        raise ProbeError("menu_listener_protocol", "Missing actual release-listener observation.")
    if value["status"] == "unavailable":
        if value["reason"] != "listener_map_missing" or value["source_count"] is not None or value["callbacks"] is not None:
            raise ProbeError("menu_listener_protocol", "Unknown listeners cannot become an empty known list.")
        return
    if (
        value["status"] != "captured"
        or value["reason"] is not None
        or type(value["source_count"]) is not int
        or not 0 <= value["source_count"] <= 32
        or type(value["callbacks"]) is not list
        or len(value["callbacks"]) > 64
    ):
        raise ProbeError("menu_listener_protocol", "Invalid bounded release-listener list.")
    positions = []
    for row in value["callbacks"]:
        validate_method_metadata(row)
        if row["entry_index"] >= value["source_count"]:
            raise ProbeError("menu_listener_protocol", "Callback entry must belong to its current source list.")
        positions.append((row["entry_index"], row["invocation_index"]))
    expected = []
    for entry in range(value["source_count"]):
        indexes = [invocation for index, invocation in positions if index == entry]
        if not indexes or indexes != list(range(len(indexes))):
            raise ProbeError("menu_listener_protocol", "Invocation lists must be complete, ordered and unique.")
        expected.extend((entry, invocation) for invocation in indexes)
    if positions != expected:
        raise ProbeError("menu_listener_protocol", "Release entries cannot be silently reordered or dropped.")


def validate_selection(value: dict) -> None:
    keys = {
        "scope", "status", "reason", "local_player_id", "response_raw", "response_name",
        "selected_option", "selected_reason", "options_id", "options_reason", "choice", "choice_reason",
    }
    if type(value) is not dict or set(value) != keys or value["scope"] != "current_local_selection":
        raise ProbeError("selection_protocol", "Unknown selection observation.")
    if value["status"] == "unavailable":
        if value["reason"] not in (
            "not_current_game", "gameplay_not_stable", "game_manager_missing",
            "spectator_not_supported", "player_map_missing", "local_player_missing",
        ) or any(value[key] is not None for key in keys - {"scope", "status", "reason"}):
            raise ProbeError("selection_protocol", "Unavailable selection must preserve explicit unknowns.")
        return
    if (
        value["status"] != "captured"
        or value["reason"] is not None
        or type(value["local_player_id"]) is not int
        or not 1 <= value["local_player_id"] <= 2147483647
        or type(value["response_raw"]) is not int
        or not -2147483648 <= value["response_raw"] <= 2147483647
        or (value["response_name"] is not None and (type(value["response_name"]) is not str or len(value["response_name"]) > 128))
    ):
        raise ProbeError("selection_protocol", "Captured selection requires an authenticated local player and raw response.")
    if value["options_id"] is None:
        if value["options_reason"] != "options_packet_missing":
            raise ProbeError("selection_protocol", "Missing options identity cannot become a default packet ID.")
    elif type(value["options_id"]) is not int or not -2147483648 <= value["options_id"] <= 2147483647 or value["options_reason"] is not None:
        raise ProbeError("selection_protocol", "Options identity must be an exact current packet ID.")
    selected = value["selected_option"]
    if selected is None:
        if value["selected_reason"] != "selected_option_missing":
            raise ProbeError("selection_protocol", "Missing selected object cannot become default sentinel values.")
    elif (
        type(selected) is not dict
        or set(selected) != {"main_index", "sub_index", "target_entity_id", "position_raw"}
        or any(type(v) is not int or not -2147483648 <= v <= 2147483647 for v in selected.values())
        or value["selected_reason"] is not None
    ):
        raise ProbeError("selection_protocol", "Selected option values must remain exact native Int32 values.")
    choice = value["choice"]
    if choice is None:
        if value["choice_reason"] != ("choice_packet_missing" if value["response_name"] == "CHOICE" else "not_current_choice"):
            raise ProbeError("selection_protocol", "Choice absence requires the current response-specific reason.")
        return
    fields = {
        "choice_id", "choice_type_raw", "choice_type_name", "count_min", "count_max",
        "single_choice_native", "chosen_count", "unmapped_count", "chosen",
    }
    if (
        type(choice) is not dict
        or set(choice) != fields
        or value["response_name"] != "CHOICE"
        or value["choice_reason"] is not None
        or any(type(choice[key]) is not int for key in ("choice_id", "choice_type_raw", "count_min", "count_max", "chosen_count", "unmapped_count"))
        or any(not -2147483648 <= choice[key] <= 2147483647 for key in ("choice_id", "choice_type_raw"))
        or not 0 <= choice["count_min"] <= choice["count_max"] <= 2147483647
        or not 0 <= choice["chosen_count"] <= 32
        or not 0 <= choice["unmapped_count"] <= choice["chosen_count"]
        or type(choice["single_choice_native"]) is not bool
        or choice["single_choice_native"] != (choice["count_max"] == 0 or (choice["count_min"] == 1 and choice["count_max"] == 1))
        or (choice["choice_type_name"] is not None and type(choice["choice_type_name"]) is not str)
        or type(choice["chosen"]) is not list
        or len(choice["chosen"]) != choice["chosen_count"]
    ):
        raise ProbeError("selection_protocol", "Incomplete current choice selection or inconsistent native single-choice semantics.")
    unmapped = 0
    for index, row in enumerate(choice["chosen"]):
        if (
            type(row) is not dict
            or set(row) != {"source_index", "entity_id", "readable", "reason"}
            or type(row["source_index"]) is not int
            or row["source_index"] != index
            or type(row["readable"]) is not bool
        ):
            raise ProbeError("selection_protocol", "Selected rows must preserve source order and read quality.")
        if row["readable"]:
            valid = type(row["entity_id"]) is int and 1 <= row["entity_id"] <= 2147483647 and row["reason"] is None
        else:
            unmapped += 1
            valid = row["entity_id"] is None and row["reason"] == "not_in_current_local_choice"
        if not valid:
            raise ProbeError("selection_protocol", "Unmapped selections cannot leak IDs or become fabricated visible entities.")
    if unmapped != choice["unmapped_count"]:
        raise ProbeError("selection_protocol", "Unmapped selected rows cannot be silently discarded.")


def validate_chosen_identity(value: dict) -> None:
    if type(value) is not dict or value.get("scope") != "current_local_selection_identity":
        raise ProbeError("chosen_identity_protocol", "Unknown current chosen identity envelope.")
    adapted = deepcopy(value)
    adapted["scope"] = "current_local_selection"
    choice = adapted.get("choice")
    if choice is not None:
        if choice.pop("identity_basis", None) != CHOSEN_IDENTITY_BASIS:
            raise ProbeError("chosen_identity_protocol", "Chosen identity must be authenticated against the current local packet/map.")
        for row in choice.get("chosen", []):
            if row.get("reason") == "not_current_entity":
                if row.get("readable") is not False or row.get("entity_id") is not None:
                    raise ProbeError("chosen_identity_protocol", "Stale chosen entities cannot disclose current IDs.")
                row["reason"] = "not_in_current_local_choice"
    validate_selection(adapted)


def validate_choice_ui(value: dict) -> None:
    fields = {"scope", "status", "reason", "local_player_id", "choice_id", "flags", "cards", "markers", "confirm_button", "toggle_button"}
    if type(value) is not dict or set(value) != fields or value["scope"] != "current_local_general_choice_ui":
        raise ProbeError("choice_ui_protocol", "Unknown local choice-UI shape.")
    if value["status"] == "unavailable":
        if value["reason"] not in {
            "not_current_game", "gameplay_not_stable", "game_manager_missing", "spectator_not_supported",
            "player_map_missing", "local_player_missing", "not_current_choice_response", "choice_packet_missing",
            "not_general_choice_family", "choice_manager_missing", "local_choice_state_missing", "local_choice_state_unbound",
        } or any(value[key] is not None for key in fields - {"scope", "status", "reason"}):
            raise ProbeError("choice_ui_protocol", "Unknown choice UI cannot become an empty visible/ready surface.")
        return
    if (
        value["status"] != "captured"
        or value["reason"] is not None
        or type(value["local_player_id"]) is not int
        or not 1 <= value["local_player_id"] <= 2147483647
        or type(value["choice_id"]) is not int
        or not -2147483648 <= value["choice_id"] <= 2147483647
    ):
        raise ProbeError("choice_ui_protocol", "Captured UI must bind exact local player and current choice ID.")
    flags = value["flags"]
    if (
        type(flags) is not dict
        or set(flags) != {"friendly_choices_shown", "last_shown_reference", "suboption_state_present", *CHOICE_STATE_FLAGS}
        or any(type(item) is not bool for item in flags.values())
    ):
        raise ProbeError("choice_ui_protocol", "Choice lifecycle flags are independent raw booleans.")
    for key in ("cards", "markers"):
        rows = value[key]
        if rows is None:
            continue
        if type(rows) is not list or len(rows) > 64:
            raise ProbeError("choice_ui_protocol", "Complete bounded candidate/marker rows required.")
        for index, row in enumerate(rows):
            expected = {"index", "entity_id", "reason"} | ({"present", "active"} if key == "cards" else set())
            if type(row) is not dict or set(row) != expected or type(row["index"]) is not int or row["index"] != index:
                raise ProbeError("choice_ui_protocol", "Choice UI rows cannot be dropped or reordered.")
            if row["entity_id"] is None:
                allowed = {"card_missing", "card_entity_missing", "not_in_current_local_choice", "not_current_entity"} if key == "cards" else {"not_in_current_local_choice"}
                if row["reason"] not in allowed:
                    raise ProbeError("choice_ui_protocol", "Unmapped UI IDs require their actual reason.")
            elif type(row["entity_id"]) is not int or not 1 <= row["entity_id"] <= 2147483647 or row["reason"] is not None:
                raise ProbeError("choice_ui_protocol", "Only current local candidate IDs are readable.")
            if key == "cards" and (
                type(row["present"]) is not bool
                or (row["active"] is None if row["present"] else row["active"] is not None)
                or (row["active"] is not None and type(row["active"]) is not bool)
                or (not row["present"] and row["reason"] != "card_missing")
            ):
                raise ProbeError("choice_ui_protocol", "Missing card cannot acquire an invented hierarchy state.")
    for key in ("confirm_button", "toggle_button"):
        button = value[key]
        if not flags["last_shown_reference"]:
            if button is not None:
                raise ProbeError("choice_ui_protocol", "Controls are not bound to the currently presented local state.")
            continue
        if (
            type(button) is not dict
            or set(button) != {"present", "active", "enabled", "release_enabled"}
            or type(button["present"]) is not bool
            or any(
                type(button[name]) is not bool if button["present"] else button[name] is not None
                for name in ("active", "enabled", "release_enabled")
            )
        ):
            raise ProbeError("choice_ui_protocol", "Actual control presence/enabled/hierarchy must remain separate.")


def validate_suboption_ui(value: dict) -> None:
    fields = {
        "scope", "status", "reason", "local_player_id", "options_id", "main_index",
        "parent_entity_id", "parent_active", "cards", "pending_cancel_present",
    }
    if type(value) is not dict or set(value) != fields or value["scope"] != "current_local_suboption_ui":
        raise ProbeError("suboption_ui_protocol", "Unknown suboption-UI shape.")
    if value["status"] == "unavailable":
        reasons = {
            "not_current_game", "gameplay_not_stable", "game_manager_missing", "spectator_not_supported",
            "player_map_missing", "local_player_missing", "not_suboption_response", "choice_manager_missing",
            "suboption_state_missing", "parent_card_missing", "parent_entity_missing", "parent_not_local",
            "parent_not_current_entity", "selected_packet_missing", "selected_main_unbound",
            "parent_not_selected_source", "subcard_ids_missing",
        }
        if value["reason"] not in reasons or any(value[key] is not None for key in fields - {"scope", "status", "reason"}):
            raise ProbeError("suboption_ui_protocol", "Unavailable UI must not invent an empty presentation.")
        return
    if (
        value["status"] != "captured"
        or value["reason"] is not None
        or any(
            type(value[key]) is not int or not low <= value[key] <= high
            for key, low, high in (
                ("local_player_id", 1, 2147483647),
                ("options_id", -2147483648, 2147483647),
                ("main_index", 0, 255),
                ("parent_entity_id", 1, 2147483647),
            )
        )
        or any(type(value[key]) is not bool for key in ("parent_active", "pending_cancel_present"))
    ):
        raise ProbeError("suboption_ui_protocol", "Current local parent, selected main and packet must remain typed.")
    flags = {name: False for name in (*CHOICE_STATE_FLAGS, "friendly_choices_shown", "last_shown_reference", "suboption_state_present")}
    validate_choice_ui({
        "scope": "current_local_general_choice_ui",
        "status": "captured",
        "reason": None,
        "local_player_id": value["local_player_id"],
        "choice_id": 0,
        "flags": flags,
        "cards": value["cards"],
        "markers": None,
        "confirm_button": None,
        "toggle_button": None,
    })


def validate_input_surface(value: dict) -> None:
    fields = {
        "scope", "status", "reason", "local_player_id", "response_raw", "response_name",
        "held_card", "flags", "last_frame_flags", "choice_packet", "pending_choice_target_native",
    }
    if type(value) is not dict or set(value) != fields or value["scope"] != "current_local_input_surface":
        raise ProbeError("input_surface_protocol", "Unknown input-surface shape.")
    if value["status"] == "unavailable":
        if value["reason"] not in {
            "not_current_game", "gameplay_not_stable", "game_manager_missing", "spectator_not_supported",
            "player_map_missing", "local_player_missing", "input_manager_missing", "input_game_state_unbound",
        } or any(value[key] is not None for key in fields - {"scope", "status", "reason"}):
            raise ProbeError("input_surface_protocol", "Unavailable surfaces cannot fabricate clear input state.")
        return
    if (
        value["status"] != "captured"
        or value["reason"] is not None
        or type(value["local_player_id"]) is not int
        or not 1 <= value["local_player_id"] <= 2147483647
        or type(value["response_raw"]) is not int
        or not -2147483648 <= value["response_raw"] <= 2147483647
        or (value["response_name"] is not None and type(value["response_name"]) is not str)
    ):
        raise ProbeError("input_surface_protocol", "Captured surfaces require exact local identity and raw response.")
    for key, names in (
        ("flags", {"targeting_hero_power", "targeting_paused", "showing_opponent_choice_ui"}),
        ("last_frame_flags", {"had_pending_choice_target", "held_in_alternate_action_area", "reverse_target_over_playfield"}),
    ):
        if type(value[key]) is not dict or set(value[key]) != names or any(type(item) is not bool for item in value[key].values()):
            raise ProbeError("input_surface_protocol", "Current and historical flags must remain typed and separate.")
    held = value["held_card"]
    if type(held) is not dict or set(held) != {"status", "present", "entity_id", "reason"} or type(held["present"]) is not bool:
        raise ProbeError("input_surface_protocol", "Missing held-card observation.")
    if held["status"] == "absent":
        valid = held["present"] is False and held["entity_id"] is None and held["reason"] is None
    elif held["status"] == "captured":
        valid = held["present"] is True and type(held["entity_id"]) is int and 1 <= held["entity_id"] <= 2147483647 and held["reason"] is None
    elif held["status"] == "unavailable":
        valid = held["present"] is True and held["entity_id"] is None and held["reason"] in {"held_entity_missing", "not_local_controller", "not_current_entity"}
    else:
        valid = False
    if not valid:
        raise ProbeError("input_surface_protocol", "Held identity must be local and current or explicitly unavailable.")
    packet = value["choice_packet"]
    if packet is not None and (
        type(packet) is not dict
        or set(packet) != {"choice_id", "choice_type_raw", "choice_type_name"}
        or any(type(packet[key]) is not int or not -2147483648 <= packet[key] <= 2147483647 for key in ("choice_id", "choice_type_raw"))
        or (packet["choice_type_name"] is not None and type(packet["choice_type_name"]) is not str)
    ):
        raise ProbeError("input_surface_protocol", "Current local packet identity is incomplete.")
    if type(value["pending_choice_target_native"]) is not bool or value["pending_choice_target_native"] != (packet is not None and packet["choice_type_name"] == "TARGET"):
        raise ProbeError("input_surface_protocol", "Pending-target predicate follows the local packet type, not a guessed response or last-frame flag.")


def validate_confirm_control(value: dict) -> None:
    fields = {
        "scope", "status", "reason", "local_player_id", "choice_id", "presented_state",
        "button", "release_listeners", "expected_callback", "ui_chosen_copy_present", "ui_chosen_copy_count",
    }
    if type(value) is not dict or set(value) != fields or value["scope"] != "current_local_general_confirm_control":
        raise ProbeError("confirm_control_protocol", "Unknown confirmation-control observation.")
    if value["status"] == "unavailable":
        if value["reason"] != "general_ui_not_bound" or any(value[key] is not None for key in fields - {"scope", "status", "reason"}):
            raise ProbeError("confirm_control_protocol", "Unbound confirmation cannot be a known absent/disabled button.")
        return
    if (
        value["status"] != "captured"
        or value["reason"] is not None
        or type(value["presented_state"]) is not bool
        or type(value["local_player_id"]) is not int
        or value["local_player_id"] <= 0
        or type(value["choice_id"]) is not int
    ):
        raise ProbeError("confirm_control_protocol", "Confirmation control requires current local choice identity.")
    expected = value["expected_callback"]
    if type(expected) is not dict:
        raise ProbeError("confirm_control_protocol", "Missing expected native callback provenance.")
    validate_method_metadata({**expected, "entry_index": 0, "invocation_index": 0})
    if (
        expected["declaring_type"] != "ChoiceCardMgr"
        or expected["method_name"] != "ConfirmChoiceButton_OnRelease"
        or expected["return_type"] != "System.Void"
        or expected["parameter_types"] != ["UIEvent"]
        or expected["target_type"] != "ChoiceCardMgr"
        or expected["target_is_current_root"] is not True
    ):
        raise ProbeError("confirm_control_protocol", "Expected callback is not the normal current choice confirmation.")
    button = value["button"]
    if not value["presented_state"]:
        if button is not None or value["release_listeners"] is not None:
            raise ProbeError("confirm_control_protocol", "A different presented state cannot own the confirm control.")
    elif (
        type(button) is not dict
        or set(button) != {"present", "exact_normal_button", "active", "enabled", "release_enabled"}
        or type(button["present"]) is not bool
        or any(
            type(button[key]) is not bool if button["present"] else button[key] is not None
            for key in ("exact_normal_button", "active", "enabled", "release_enabled")
        )
    ):
        raise ProbeError("confirm_control_protocol", "Confirmation button state must be complete or explicitly absent.")
    if button is not None and button["present"]:
        validate_listeners(value["release_listeners"])
    elif value["release_listeners"] is not None:
        raise ProbeError("confirm_control_protocol", "An absent confirm control has no current listener list.")
    present, count = value["ui_chosen_copy_present"], value["ui_chosen_copy_count"]
    if type(present) is not bool or ((type(count) is not int or not 0 <= count <= 32) if present else count is not None):
        raise ProbeError("confirm_control_protocol", "UI selection-copy presence/count are not network submission evidence.")


def callback_verified(value: dict) -> bool:
    validate_control = validate_confirm_control
    validate_control(value)
    if value["status"] != "captured" or value["release_listeners"] is None or value["release_listeners"]["status"] != "captured":
        return False
    callbacks = value["release_listeners"]["callbacks"]
    return len(callbacks) == 1 and all(callbacks[0].get(key) == item for key, item in value["expected_callback"].items())


def validate_selected_branch(value: dict | None) -> None:
    if value is None:
        return
    fields = {
        "scope", "status", "reason", "local_player_id", "options_id",
        "main_index", "sub_index", "source_entity_id", "selected_entity_id", "card_face_read",
    }
    if type(value) is not dict or set(value) != fields or value["scope"] != "current_local_selected_branch_identity" or value["card_face_read"] is not False:
        raise ProbeError("selected_branch_protocol", "Current selected identity cannot assert a hidden card face.")
    if value["status"] in ("not_applicable", "unavailable"):
        if any(value[key] is not None for key in fields - {"scope", "status", "reason", "card_face_read"}) or (
            value["reason"] is not None
            if value["status"] == "not_applicable"
            else value["reason"] not in (
                "selected_packet_missing", "selected_main_unbound", "selected_main_missing",
                "selected_suboptions_missing", "selected_sub_unbound", "selected_entities_not_current_local",
            )
        ):
            raise ProbeError("selected_branch_protocol", "Unavailable selection identity cannot fabricate a bound branch.")
        return
    if (
        value["status"] != "captured"
        or value["reason"] is not None
        or any(
            type(value[key]) is not int or not low <= value[key] <= high
            for key, low, high in (
                ("local_player_id", 1, 2147483647),
                ("options_id", -2147483648, 2147483647),
                ("main_index", 0, 255),
                ("sub_index", -1, 63),
                ("source_entity_id", 1, 2147483647),
                ("selected_entity_id", 1, 2147483647),
            )
        )
        or (value["sub_index"] == -1 and value["selected_entity_id"] != value["source_entity_id"])
    ):
        raise ProbeError("selected_branch_protocol", "Selected local identity needs exact native source, branch and indices.")
