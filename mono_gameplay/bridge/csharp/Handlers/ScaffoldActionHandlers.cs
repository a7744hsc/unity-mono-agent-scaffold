using System;
using System.Collections;
using System.Collections.Generic;
using System.Reflection;
using LabBridge.Core;
using LabCollection;

namespace LabBridge.Handlers
{
    internal static class ScaffoldActionHandlers
    {
        internal static void Register(Dictionary<string, IActionHandler> actions)
        {
            actions["menu.start_demo_match"] = new StartDemoMatchHandler();
            actions["menu.settle_demo_match"] = new SettleDemoMatchHandler();
            actions["scaffold.play_card"] = new PlayCardActionHandler();
            actions["scaffold.attack"] = new AttackActionHandler();
            actions["scaffold.end_turn"] = new EndTurnActionHandler();
        }

        internal static void SetField(string owner, string fieldName, object instance, object value)
        {
            FieldInfo fi = Metadata.ResolveField(owner, fieldName, instance == null);
            fi.SetValue(instance, value);
        }
    }

    internal sealed class StartDemoMatchHandler : IActionHandler
    {
        private sealed class Prepared
        {
            internal object Scene;
            internal string RequestedEpoch;
        }

        public object InspectAndPrepare(JsonArgs args, int optionalRootsMask, out string inspectionJson)
        {
            object scene = Data.Field("SceneMgr", "s_instance", null);
            Guards.Require(scene != null, "scene_missing");
            Guards.Require(Data.Int(Data.Field("SceneMgr", "m_mode", scene)) == Profile.Token("Scene.HUB"), "not_in_hub");
            Guards.Require((bool)Data.Field("SceneMgr", "m_sceneLoaded", scene) && !(bool)Data.Field("SceneMgr", "m_transitioning", scene), "scene_not_ready");
            Guards.Require(Data.Field("GameState", "s_instance", null) == null, "active_game_state_present");
            string epoch = args.GetString("match_uuid", "demo-match-" + Environment.TickCount.ToString());
            inspectionJson = new JsonWriter(96).BeginObject().Key("scene_raw", true).WriteInt(3).Key("match_uuid").WriteString(epoch).EndObject().ToString();
            return new Prepared { Scene = scene, RequestedEpoch = epoch };
        }

        public void RecheckAndDispatch(object preparedState, JsonArgs args, out string dispatchJson)
        {
            var prep = (Prepared)preparedState;
            object scene = Data.Field("SceneMgr", "s_instance", null);
            Guards.Require(ReferenceEquals(scene, prep.Scene), "scene_instance_changed");
            Guards.Require(Data.Int(Data.Field("SceneMgr", "m_mode", scene)) == Profile.Token("Scene.HUB"), "scene_changed_before_dispatch");
            Guards.Require(Data.Field("GameState", "s_instance", null) == null, "active_game_state_present");

            object newGs = Data.Call("GameState", "CreateDefaultMatch", null, prep.RequestedEpoch);
            ScaffoldActionHandlers.SetField("GameState", "s_instance", null, newGs);
            ScaffoldActionHandlers.SetField("SceneMgr", "m_mode", scene, Profile.Token("Scene.GAMEPLAY"));
            dispatchJson = new JsonWriter(96).BeginObject().Key("started", true).WriteBool(true).Key("match_uuid").WriteString(prep.RequestedEpoch).EndObject().ToString();
        }

        public bool PollCompletion(object preparedState, JsonArgs args, out string terminalState, out string terminalReason, out string pollJson)
        {
            object scene = Data.Field("SceneMgr", "s_instance", null);
            object gs = Data.Field("GameState", "s_instance", null);
            if (scene != null && gs != null && Data.Int(Data.Field("SceneMgr", "m_mode", scene)) == Profile.Token("Scene.GAMEPLAY"))
            {
                terminalState = "completed";
                terminalReason = "demo_match_started";
                pollJson = new JsonWriter(64).BeginObject().Key("scene_raw", true).WriteInt(4).EndObject().ToString();
                return true;
            }
            terminalState = null;
            terminalReason = null;
            pollJson = null;
            return false;
        }

        public void ReleaseState(object preparedState) { }
    }

    internal sealed class SettleDemoMatchHandler : IActionHandler
    {
        public object InspectAndPrepare(JsonArgs args, int optionalRootsMask, out string inspectionJson)
        {
            object scene = Data.Field("SceneMgr", "s_instance", null);
            object gs = Data.Field("GameState", "s_instance", null);
            Guards.Require(scene != null && gs != null, "no_completed_match");
            Guards.Require(Data.Int(Data.Field("GameState", "StateTag", gs)) == Profile.Token("Match.COMPLETE"), "match_not_complete");
            inspectionJson = new JsonWriter(64).BeginObject().Key("outcome", true).WriteString((string)Data.Field("GameState", "Outcome", gs)).EndObject().ToString();
            return gs;
        }

        public void RecheckAndDispatch(object preparedState, JsonArgs args, out string dispatchJson)
        {
            object gs = Data.Field("GameState", "s_instance", null);
            Guards.Require(ReferenceEquals(gs, preparedState), "game_state_changed");
            Guards.Require(Data.Int(Data.Field("GameState", "StateTag", gs)) == Profile.Token("Match.COMPLETE"), "match_not_complete");
            Data.Call("OwnedFixtureHost", "ResetIdleMenu", null);
            dispatchJson = "{\"settled\":true}";
        }

        public bool PollCompletion(object preparedState, JsonArgs args, out string terminalState, out string terminalReason, out string pollJson)
        {
            object scene = Data.Field("SceneMgr", "s_instance", null);
            if (scene != null && Data.Int(Data.Field("SceneMgr", "m_mode", scene)) == Profile.Token("Scene.HUB") && Data.Field("GameState", "s_instance", null) == null)
            {
                terminalState = "completed";
                terminalReason = "settled_to_hub";
                pollJson = "{\"scene_raw\":3}";
                return true;
            }
            terminalState = null;
            terminalReason = null;
            pollJson = null;
            return false;
        }

        public void ReleaseState(object preparedState) { }
    }

    internal sealed class PlayCardActionHandler : IActionHandler
    {
        private sealed class Prepared
        {
            internal object Game;
            internal object Card;
            internal int Turn;
            internal int EntityId;
        }

        private static object FindById(IList list, int entityId)
        {
            if (list == null) return null;
            for (int i = 0; i < list.Count; i++)
            {
                if (Data.Int(Data.Field("DemoEntity", "EntityId", list[i])) == entityId)
                {
                    return list[i];
                }
            }
            return null;
        }

        public object InspectAndPrepare(JsonArgs args, int optionalRootsMask, out string inspectionJson)
        {
            object scene = Data.Field("SceneMgr", "s_instance", null);
            Guards.Require(scene != null && !(bool)Data.Field("SceneMgr", "m_transitioning", scene), "scene_not_ready");
            object gs = Data.Field("GameState", "s_instance", null);
            Guards.Require(gs != null && (bool)Data.Call("GameState", "IsRunning", gs), "game_not_running");
            int turn = Data.Int(Data.Call("GameState", "GetTurn", gs));
            int expectedTurn = args.GetInt("expected_turn", turn);
            Guards.Require(turn == expectedTurn, "turn_mismatch");
            int entityId = args.GetInt("source_entity_id", 0);
            var hand = Data.Field("GameState", "Hand", gs) as IList;
            object card = FindById(hand, entityId);
            Guards.Require(card != null, "card_not_in_hand");
            int cost = Data.Int(Data.Field("DemoEntity", "Cost", card));
            int mana = Data.Int(Data.Field("GameState", "ManaAvailable", gs));
            Guards.Require(cost <= mana, "insufficient_mana");
            inspectionJson = new JsonWriter(96).BeginObject().Key("entity_id", true).WriteInt(entityId).Key("turn").WriteInt(turn).EndObject().ToString();
            return new Prepared { Game = gs, Card = card, Turn = turn, EntityId = entityId };
        }

        public void RecheckAndDispatch(object preparedState, JsonArgs args, out string dispatchJson)
        {
            var prep = (Prepared)preparedState;
            object gs = Data.Field("GameState", "s_instance", null);
            Guards.Require(ReferenceEquals(gs, prep.Game) && (bool)Data.Call("GameState", "IsRunning", gs), "game_changed_before_dispatch");
            Guards.Require(Data.Int(Data.Call("GameState", "GetTurn", gs)) == prep.Turn, "turn_changed_before_dispatch");
            var hand = Data.Field("GameState", "Hand", gs) as IList;
            Guards.Require(ReferenceEquals(FindById(hand, prep.EntityId), prep.Card), "hand_card_changed");
            int cost = Data.Int(Data.Field("DemoEntity", "Cost", prep.Card));
            int mana = Data.Int(Data.Field("GameState", "ManaAvailable", gs));
            Guards.Require(cost <= mana, "insufficient_mana");

            hand.Remove(prep.Card);
            ScaffoldActionHandlers.SetField("GameState", "ManaAvailable", gs, mana - cost);
            string kind = (string)Data.Field("DemoEntity", "Kind", prep.Card);
            if (kind == "minion")
            {
                ScaffoldActionHandlers.SetField("DemoEntity", "Exhausted", prep.Card, true);
                (Data.Field("GameState", "FriendlyBoard", gs) as IList).Add(prep.Card);
            }
            else
            {
                int dmg = Data.Int(Data.Field("DemoEntity", "Attack", prep.Card));
                int nextHp = Data.Int(Data.Field("GameState", "OppHeroHp", gs)) - dmg;
                ScaffoldActionHandlers.SetField("GameState", "OppHeroHp", gs, nextHp);
                if (nextHp <= 0)
                {
                    ScaffoldActionHandlers.SetField("GameState", "StateTag", gs, Profile.Token("Match.COMPLETE"));
                    ScaffoldActionHandlers.SetField("GameState", "Outcome", gs, "win");
                }
            }
            dispatchJson = new JsonWriter(64).BeginObject().Key("played_entity_id", true).WriteInt(prep.EntityId).EndObject().ToString();
        }

        public bool PollCompletion(object preparedState, JsonArgs args, out string terminalState, out string terminalReason, out string pollJson)
        {
            var prep = (Prepared)preparedState;
            var hand = Data.Field("GameState", "Hand", prep.Game) as IList;
            if (FindById(hand, prep.EntityId) == null)
            {
                terminalState = "completed";
                terminalReason = "card_played";
                pollJson = "{\"card_removed_from_hand\":true}";
                return true;
            }
            terminalState = null;
            terminalReason = null;
            pollJson = null;
            return false;
        }

        public void ReleaseState(object preparedState) { }
    }

    internal sealed class AttackActionHandler : IActionHandler
    {
        private sealed class Prepared
        {
            internal object Game;
            internal object Attacker;
            internal int Turn;
            internal int AttackerId;
        }

        public object InspectAndPrepare(JsonArgs args, int optionalRootsMask, out string inspectionJson)
        {
            object gs = Data.Field("GameState", "s_instance", null);
            Guards.Require(gs != null && (bool)Data.Call("GameState", "IsRunning", gs), "game_not_running");
            int turn = Data.Int(Data.Call("GameState", "GetTurn", gs));
            int attackerId = args.GetInt("source_entity_id", 0);
            var board = Data.Field("GameState", "FriendlyBoard", gs) as IList;
            object attacker = null;
            if (board != null)
            {
                for (int i = 0; i < board.Count; i++)
                {
                    if (Data.Int(Data.Field("DemoEntity", "EntityId", board[i])) == attackerId)
                    {
                        attacker = board[i];
                        break;
                    }
                }
            }
            Guards.Require(attacker != null, "attacker_not_on_board");
            Guards.Require(!(bool)Data.Field("DemoEntity", "Exhausted", attacker), "attacker_exhausted");
            inspectionJson = new JsonWriter(64).BeginObject().Key("attacker_id", true).WriteInt(attackerId).EndObject().ToString();
            return new Prepared { Game = gs, Attacker = attacker, Turn = turn, AttackerId = attackerId };
        }

        public void RecheckAndDispatch(object preparedState, JsonArgs args, out string dispatchJson)
        {
            var prep = (Prepared)preparedState;
            object gs = Data.Field("GameState", "s_instance", null);
            Guards.Require(ReferenceEquals(gs, prep.Game) && (bool)Data.Call("GameState", "IsRunning", gs), "game_changed_before_dispatch");
            Guards.Require(Data.Int(Data.Call("GameState", "GetTurn", gs)) == prep.Turn, "turn_changed_before_dispatch");
            Guards.Require(!(bool)Data.Field("DemoEntity", "Exhausted", prep.Attacker), "attacker_exhausted");

            ScaffoldActionHandlers.SetField("DemoEntity", "Exhausted", prep.Attacker, true);
            int atk = Data.Int(Data.Field("DemoEntity", "Attack", prep.Attacker));
            int nextHp = Data.Int(Data.Field("GameState", "OppHeroHp", gs)) - atk;
            ScaffoldActionHandlers.SetField("GameState", "OppHeroHp", gs, nextHp);
            if (nextHp <= 0)
            {
                ScaffoldActionHandlers.SetField("GameState", "StateTag", gs, Profile.Token("Match.COMPLETE"));
                ScaffoldActionHandlers.SetField("GameState", "Outcome", gs, "win");
            }
            dispatchJson = new JsonWriter(64).BeginObject().Key("opp_hero_hp", true).WriteInt(nextHp).EndObject().ToString();
        }

        public bool PollCompletion(object preparedState, JsonArgs args, out string terminalState, out string terminalReason, out string pollJson)
        {
            var prep = (Prepared)preparedState;
            if ((bool)Data.Field("DemoEntity", "Exhausted", prep.Attacker))
            {
                terminalState = "completed";
                terminalReason = "attack_resolved";
                pollJson = "{\"exhausted\":true}";
                return true;
            }
            terminalState = null;
            terminalReason = null;
            pollJson = null;
            return false;
        }

        public void ReleaseState(object preparedState) { }
    }

    internal sealed class EndTurnActionHandler : IActionHandler
    {
        private sealed class Prepared
        {
            internal object Game;
            internal int TurnBefore;
        }

        public object InspectAndPrepare(JsonArgs args, int optionalRootsMask, out string inspectionJson)
        {
            object gs = Data.Field("GameState", "s_instance", null);
            Guards.Require(gs != null && (bool)Data.Call("GameState", "IsRunning", gs), "game_not_running");
            int turn = Data.Int(Data.Call("GameState", "GetTurn", gs));
            int expected = args.GetInt("expected_turn", turn);
            Guards.Require(turn == expected, "turn_mismatch");
            inspectionJson = new JsonWriter(64).BeginObject().Key("turn", true).WriteInt(turn).EndObject().ToString();
            return new Prepared { Game = gs, TurnBefore = turn };
        }

        public void RecheckAndDispatch(object preparedState, JsonArgs args, out string dispatchJson)
        {
            var prep = (Prepared)preparedState;
            object gs = Data.Field("GameState", "s_instance", null);
            Guards.Require(ReferenceEquals(gs, prep.Game) && (bool)Data.Call("GameState", "IsRunning", gs), "game_changed_before_dispatch");
            int turn = Data.Int(Data.Call("GameState", "GetTurn", gs));
            Guards.Require(turn == prep.TurnBefore, "turn_changed_before_dispatch");

            int delayTicks = args.GetInt("delay_completion_ticks", 0);
            if ((bool)Data.Field("GameState", "ThrowAfterDispatch", gs))
            {
                throw new DispatchedHandlerFailure("simulated_post_dispatch_exception");
            }
            int nextTurn = turn + 1;
            int nextMax = Math.Min(10, Data.Int(Data.Field("GameState", "ManaMax", gs)) + 1);
            ScaffoldActionHandlers.SetField("GameState", "Turn", gs, nextTurn);
            ScaffoldActionHandlers.SetField("GameState", "ManaMax", gs, nextMax);
            ScaffoldActionHandlers.SetField("GameState", "ManaAvailable", gs, nextMax);
            ScaffoldActionHandlers.SetField("GameState", "PendingTicksRemaining", gs, delayTicks);
            var board = Data.Field("GameState", "FriendlyBoard", gs) as IList;
            if (board != null)
            {
                for (int i = 0; i < board.Count; i++)
                {
                    ScaffoldActionHandlers.SetField("DemoEntity", "Exhausted", board[i], false);
                }
            }
            dispatchJson = new JsonWriter(64).BeginObject().Key("turn_now", true).WriteInt(nextTurn).EndObject().ToString();
        }

        public bool PollCompletion(object preparedState, JsonArgs args, out string terminalState, out string terminalReason, out string pollJson)
        {
            var prep = (Prepared)preparedState;
            int pending = Data.Int(Data.Field("GameState", "PendingTicksRemaining", prep.Game));
            int turnNow = Data.Int(Data.Call("GameState", "GetTurn", prep.Game));
            if (pending <= 0 && turnNow > prep.TurnBefore)
            {
                terminalState = "completed";
                terminalReason = "turn_advanced";
                pollJson = new JsonWriter(64).BeginObject().Key("turn_now", true).WriteInt(turnNow).EndObject().ToString();
                return true;
            }
            terminalState = null;
            terminalReason = null;
            pollJson = new JsonWriter(64).BeginObject().Key("pending_ticks", true).WriteInt(pending).EndObject().ToString();
            return false;
        }

        public void ReleaseState(object preparedState) { }
    }
}
