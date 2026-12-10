using System;
using System.Collections;
using System.Collections.Generic;
using System.Text;
using LabBridge.Core;
using LabCollection;

namespace LabBridge.Readers
{
    internal static class ScaffoldStateReaders
    {
        internal static void Register(Dictionary<string, IReadHandler> readers)
        {
            readers["read.bridge_health"] = new BridgeHealthReader();
            readers["read.connection"] = new ConnectionReader();
            readers["read.scaffold_state"] = new ScaffoldMatchStateReader();
        }
    }

    internal sealed class BridgeHealthReader : IReadHandler
    {
        public string Read(JsonArgs args, int optionalRootsMask, int nativeDomainId)
        {
            int padBytes = args.GetInt("pad_bytes", 0);
            Guards.Require(padBytes >= 0 && padBytes <= 420000, "pad_bytes_out_of_range");
            string padding = padBytes > 0 ? new string('x', padBytes) : "";
            return new JsonWriter(padding.Length + 512)
                .BeginObject()
                .Key("ok", true).WriteBool(true)
                .Key("domain_id").WriteInt(nativeDomainId)
                .Key("channels").WriteRawJson(ChannelRegistry.BuildChannelSnapshotJson())
                .Key("padding").WriteString(padding)
                .EndObject()
                .ToString();
        }
    }

    internal sealed class ConnectionReader : IReadHandler
    {
        public string Read(JsonArgs args, int optionalRootsMask, int nativeDomainId)
        {
            object scene = Data.Field("SceneMgr", "s_instance", null);
            Guards.Require(scene != null, "scene_missing");
            object gs = (optionalRootsMask & 1) != 0 ? Data.Field("GameState", "s_instance", null) : null;
            string uuid = gs != null ? (string)Data.Field("GameState", "MatchUuid", gs) : null;
            return new JsonWriter(256)
                .BeginObject()
                .Key("scene_raw", true).WriteInt(Data.Int(Data.Field("SceneMgr", "m_mode", scene)))
                .Key("next_scene_raw").WriteInt(Data.Int(Data.Field("SceneMgr", "m_nextMode", scene)))
                .Key("scene_loaded").WriteBool((bool)Data.Field("SceneMgr", "m_sceneLoaded", scene))
                .Key("transitioning").WriteBool((bool)Data.Field("SceneMgr", "m_transitioning", scene))
                .Key("logged_in").WriteBool(true)
                .Key("game_server_connected").WriteBool(true)
                .Key("finding_game").WriteBool(false)
                .Key("dialog_shown").WriteBool(false)
                .Key("dialog_state_raw").WriteInt(0)
                .Key("reconnect_dialog").WriteBool(false)
                .Key("reconnecting_game").WriteBool(false)
                .Key("restoring_game").WriteBool(false)
                .Key("util_reconnecting").WriteBool(false)
                .Key("full_reset_required").WriteBool(false)
                .Key("game_state_present").WriteBool(gs != null)
                .Key("match_uuid").WriteString(uuid)
                .EndObject()
                .ToString();
        }
    }

    internal sealed class ScaffoldMatchStateReader : IReadHandler
    {
        private static void WriteEntities(JsonWriter w, IList list)
        {
            w.BeginArray();
            if (list != null)
            {
                for (int i = 0; i < list.Count; i++)
                {
                    object item = list[i];
                    if (i > 0) w.Comma();
                    w.BeginObject()
                        .Key("entity_id", true).WriteInt(Data.Int(Data.Field("DemoEntity", "EntityId", item)))
                        .Key("card_id").WriteString((string)Data.Field("DemoEntity", "CardId", item))
                        .Key("name").WriteString((string)Data.Field("DemoEntity", "Name", item))
                        .Key("kind").WriteString((string)Data.Field("DemoEntity", "Kind", item))
                        .Key("cost").WriteInt(Data.Int(Data.Field("DemoEntity", "Cost", item)))
                        .Key("attack").WriteInt(Data.Int(Data.Field("DemoEntity", "Attack", item)))
                        .Key("health").WriteInt(Data.Int(Data.Field("DemoEntity", "Health", item)))
                        .Key("exhausted").WriteBool((bool)Data.Field("DemoEntity", "Exhausted", item))
                        .EndObject();
                }
            }
            w.EndArray();
        }

        public string Read(JsonArgs args, int optionalRootsMask, int nativeDomainId)
        {
            object scene = Data.Field("SceneMgr", "s_instance", null);
            Guards.Require(scene != null && Data.Int(Data.Field("SceneMgr", "m_mode", scene)) == Profile.Token("Scene.GAMEPLAY"), "not_loaded_gameplay");
            Guards.Require(!(bool)Data.Field("SceneMgr", "m_transitioning", scene), "scene_transitioning");
            object gs = Data.Field("GameState", "s_instance", null);
            Guards.Require(gs != null, "game_state_missing");

            int stateTag = Data.Int(Data.Field("GameState", "StateTag", gs));
            var w = new JsonWriter(1024)
                .BeginObject()
                .Key("match_uuid", true).WriteString((string)Data.Field("GameState", "MatchUuid", gs))
                .Key("state_tag").WriteInt(stateTag)
                .Key("is_complete").WriteBool(stateTag == Profile.Token("Match.COMPLETE"))
                .Key("outcome").WriteString((string)Data.Field("GameState", "Outcome", gs))
                .Key("turn").WriteInt(Data.Int(Data.Call("GameState", "GetTurn", gs)))
                .Key("mana_available").WriteInt(Data.Int(Data.Field("GameState", "ManaAvailable", gs)))
                .Key("mana_max").WriteInt(Data.Int(Data.Field("GameState", "ManaMax", gs)))
                .Key("self_hero_hp").WriteInt(Data.Int(Data.Field("GameState", "SelfHeroHp", gs)))
                .Key("opp_hero_hp").WriteInt(Data.Int(Data.Field("GameState", "OppHeroHp", gs)))
                .Key("hand");
            WriteEntities(w, Data.Field("GameState", "Hand", gs) as IList);
            w.Key("friendly_board");
            WriteEntities(w, Data.Field("GameState", "FriendlyBoard", gs) as IList);
            w.Key("enemy_board");
            WriteEntities(w, Data.Field("GameState", "EnemyBoard", gs) as IList);
            return w.EndObject().ToString();
        }
    }
}
