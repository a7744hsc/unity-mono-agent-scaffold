namespace Synthetic;

public enum SparseKind
{
    [System.ComponentModel.Description("Synthetic negative value; not game data.")]
    Negative = -7,
    Zero = 0,
    High = 42,
    Alias = 42,
    LowerAfterHigh = 3,
}

public enum UnsupportedByteKind : byte { One = 1 }

// Only this invented assembly is used by tests. It has no client dependency.
public class State<T>
{
    static State() => throw new InvalidOperationException("Synthetic fixture must never execute.");
    public int Turn;
    public T? Current { get; set; }
    public void Reset() => Turn = 0;
    public int Advance(int value)
    {
        Turn += value;
        Reset();
        return Turn;
    }
    public U Echo<U>(ref U input) => input;
    public class Entity
    {
        public int ID;
    }
}
