using System;
using System.Globalization;
using LabBridge.Core;

namespace LabCollection
{
    internal sealed class ReadFailure : GateFailure
    {
        internal ReadFailure(string code) : base(code)
        {
        }
    }

    internal static class Data
    {
        internal static Type Type(string name)
        {
            return Metadata.ResolveType(name);
        }

        internal static object Field(string owner, string name, object instance)
        {
            return Metadata.GetField(owner, name, instance);
        }

        internal static object Call(string owner, string key, object instance, params object[] args)
        {
            return Metadata.Call(owner, key, instance, args);
        }

        internal static int Int(object value)
        {
            if (value == null)
            {
                throw new ReadFailure("integer_unknown");
            }
            return Convert.ToInt32(value, CultureInfo.InvariantCulture);
        }
    }
}
