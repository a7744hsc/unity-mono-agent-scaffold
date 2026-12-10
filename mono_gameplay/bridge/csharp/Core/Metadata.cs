using System;
using System.Collections.Generic;
using System.Reflection;
using System.Threading;

namespace LabBridge.Core
{
    internal static class Metadata
    {
        private const BindingFlags AllDeclared =
            BindingFlags.Public | BindingFlags.NonPublic |
            BindingFlags.Instance | BindingFlags.Static | BindingFlags.DeclaredOnly;

        private static readonly Dictionary<string, Type> TypeCache = new Dictionary<string, Type>();
        private static readonly Dictionary<string, FieldInfo> FieldCache = new Dictionary<string, FieldInfo>();
        private static readonly Dictionary<string, MethodInfo> MethodCache = new Dictionary<string, MethodInfo>();

        internal static Assembly FindAssembly(string expectedName)
        {
            Assembly[] loaded = AppDomain.CurrentDomain.GetAssemblies();
            for (int i = 0; i < loaded.Length; i++)
            {
                Assembly candidate = loaded[i];
                if (candidate.GetName().Name == expectedName)
                {
                    return candidate;
                }
            }
            throw new GateFailure("module_missing");
        }

        private static void ResolveAssemblyTarget(string typeKey, out string assemblyName, out string assemblyMvid)
        {
            int role = Profile.AssemblyRole(typeKey);
            if (role == 1)
            {
                assemblyName = Profile.CoreAssembly;
                assemblyMvid = Profile.CoreMvid;
            }
            else
            {
                assemblyName = Profile.GameAssembly;
                assemblyMvid = Profile.GameMvid;
            }
        }

        internal static Type ResolveType(string name)
        {
            Type cached;
            if (TypeCache.TryGetValue(name, out cached))
            {
                return cached;
            }
            string asmName, asmMvid;
            ResolveAssemblyTarget(name, out asmName, out asmMvid);
            Assembly assembly = FindAssembly(asmName);
            Type found = assembly.GetType(name, false, false);
            int expectedToken = Profile.Token(name);
            Guards.Require(
                found != null
                && string.Equals(found.Module.ModuleVersionId.ToString(), asmMvid, StringComparison.OrdinalIgnoreCase)
                && found.MetadataToken == expectedToken,
                "type_mismatch");
            TypeCache[name] = found;
            return found;
        }

        internal static FieldInfo ResolveField(string owner, string fieldName, bool expectStatic)
        {
            string key = owner + "." + fieldName;
            FieldInfo cached;
            if (!FieldCache.TryGetValue(key, out cached))
            {
                Type ownerType = ResolveType(owner);
                FieldInfo field = ownerType.GetField(fieldName, AllDeclared);
                int expectedToken = Profile.Token(key);
                Guards.Require(field != null && field.MetadataToken == expectedToken, "field_mismatch");
                FieldCache[key] = field;
                cached = field;
            }
            Guards.Require(cached.IsStatic == expectStatic, "field_static_mismatch");
            return cached;
        }

        internal static object GetField(string owner, string fieldName, object instance)
        {
            FieldInfo field = ResolveField(owner, fieldName, instance == null);
            return field.GetValue(instance);
        }

        internal static MethodInfo ResolveMethod(string owner, string methodKey, int argCount, bool expectStatic)
        {
            string fullKey = owner + "." + methodKey;
            MethodInfo cached;
            if (!MethodCache.TryGetValue(fullKey, out cached))
            {
                Type ownerType = ResolveType(owner);
                int expectedToken = Profile.Token(fullKey);
                MethodInfo matched = null;
                MethodInfo[] methods = ownerType.GetMethods(AllDeclared);
                for (int i = 0; i < methods.Length; i++)
                {
                    if (methods[i].MetadataToken == expectedToken)
                    {
                        matched = methods[i];
                        break;
                    }
                }
                Guards.Require(matched != null, "method_missing");
                MethodCache[fullKey] = matched;
                cached = matched;
            }
            Guards.Require(cached.IsStatic == expectStatic && cached.GetParameters().Length == argCount, "method_mismatch");
            return cached;
        }

        internal static object Call(string owner, string methodKey, object instance, params object[] arguments)
        {
            object[] args = arguments ?? new object[0];
            MethodInfo method = ResolveMethod(owner, methodKey, args.Length, instance == null);
            try
            {
                return method.Invoke(instance, args);
            }
            catch (TargetInvocationException tie)
            {
                GateFailure gf = tie.InnerException as GateFailure;
                if (gf != null)
                {
                    throw gf;
                }
                throw new GateFailure("handler_invoke_exception");
            }
        }

        internal static SynchronizationContext VerifyUnityMainThread(int expectedDomainId)
        {
            Guards.Require(expectedDomainId >= 0 && AppDomain.CurrentDomain != null, "domain_mismatch");
            SynchronizationContext ctx = SynchronizationContext.Current;
            Type unityCtxType = ResolveType("UnityEngine.UnitySynchronizationContext");
            Guards.Require(ctx != null && ctx.GetType() == unityCtxType, "not_unity_sync_context");
            int mainThreadId = (int)GetField("UnityEngine.UnitySynchronizationContext", "m_MainThreadID", ctx);
            Guards.Require(Thread.CurrentThread.ManagedThreadId == mainThreadId, "not_context_main_thread");
            return ctx;
        }
    }
}
