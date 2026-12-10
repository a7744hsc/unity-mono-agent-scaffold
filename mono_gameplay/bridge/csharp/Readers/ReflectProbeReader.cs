using System;
using System.Collections;
using System.Collections.Generic;
using System.Globalization;
using System.Reflection;
using LabBridge.Core;
using LabCollection;

namespace LabBridge.Readers
{
    internal static class ReflectProbeReader
    {
        internal static void Register(Dictionary<string, IReadHandler> readers)
        {
            readers["read.reflect_probe"] = new ReflectProbeReadHandler();
        }
    }

    internal sealed class ReflectProbeReadHandler : IReadHandler
    {
        private const BindingFlags AllInstance = BindingFlags.Instance | BindingFlags.Public | BindingFlags.NonPublic;
        private const BindingFlags AllStatic = BindingFlags.Static | BindingFlags.Public | BindingFlags.NonPublic | BindingFlags.DeclaredOnly;

        public string Read(JsonArgs args, int optionalRootsMask, int nativeDomainId)
        {
            string mode = args.GetString("mode", "scene_summary");
            if (mode == "scene_summary")
            {
                object scene = Data.Field("SceneMgr", "s_instance", null);
                Guards.Require(scene != null, "scene_missing");
                object gs = (optionalRootsMask & 1) != 0 ? Data.Field("GameState", "s_instance", null) : null;
                return new JsonWriter(192)
                    .BeginObject()
                    .Key("scene_raw", true).WriteInt(Data.Int(Data.Field("SceneMgr", "m_mode", scene)))
                    .Key("scene_loaded").WriteBool((bool)Data.Field("SceneMgr", "m_sceneLoaded", scene))
                    .Key("transitioning").WriteBool((bool)Data.Field("SceneMgr", "m_transitioning", scene))
                    .Key("game_state_present").WriteBool(gs != null)
                    .EndObject()
                    .ToString();
            }
            if (mode == "dump_type")
            {
                string typeName = args.GetString("type_name", null);
                Guards.Require(!string.IsNullOrEmpty(typeName), "probe_type_name_missing");
                Assembly asm = Metadata.FindAssembly(Profile.GameAssembly);
                Type found = asm.GetType(typeName, false, false);
                Guards.Require(found != null, "probe_type_not_found");
                var w = new JsonWriter(512).BeginObject()
                    .Key("type_name", true).WriteString(found.FullName)
                    .Key("fields").BeginArray();
                FieldInfo[] fields = found.GetFields(AllStatic | AllInstance);
                for (int i = 0; i < fields.Length; i++)
                {
                    if (i > 0) w.Comma();
                    w.BeginObject()
                        .Key("name", true).WriteString(fields[i].Name)
                        .Key("field_type").WriteString(fields[i].FieldType.FullName)
                        .Key("is_static").WriteBool(fields[i].IsStatic)
                        .EndObject();
                }
                return w.EndArray().EndObject().ToString();
            }
            if (mode == "eval_path")
            {
                string typeName = args.GetString("type_name", null);
                string pathExpr = args.GetString("path", "");
                Guards.Require(!string.IsNullOrEmpty(typeName), "probe_type_name_missing");
                Assembly asm = Metadata.FindAssembly(Profile.GameAssembly);
                Type curType = asm.GetType(typeName, false, false);
                Guards.Require(curType != null, "probe_type_not_found");
                object curVal = null;
                if (!string.IsNullOrEmpty(pathExpr))
                {
                    string[] parts = pathExpr.Split('.');
                    for (int i = 0; i < parts.Length; i++)
                    {
                        Guards.Require(curType != null, "probe_null_intermediate");
                        FieldInfo fi = curType.GetField(parts[i], curVal == null ? AllStatic : AllInstance);
                        Guards.Require(fi != null, "probe_field_not_found");
                        curVal = fi.GetValue(curVal);
                        curType = curVal != null ? curVal.GetType() : fi.FieldType;
                    }
                }
                var w = new JsonWriter(256).BeginObject()
                    .Key("type", true).WriteString(curType != null ? curType.FullName : null);
                if (curVal == null) w.Key("value").WriteNull();
                else if (curVal is bool) w.Key("value").WriteBool((bool)curVal);
                else if (curVal is int || curVal is Enum) w.Key("value").WriteInt(Convert.ToInt32(curVal, CultureInfo.InvariantCulture));
                else w.Key("value").WriteString(curVal.ToString());
                return w.EndObject().ToString();
            }
            throw new ReadFailure("probe_unknown_mode");
        }
    }
}
