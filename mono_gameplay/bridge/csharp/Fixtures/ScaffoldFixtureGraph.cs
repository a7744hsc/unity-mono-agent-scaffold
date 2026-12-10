using System;
using System.Collections.Generic;
using System.Threading;

namespace UnityEngine
{
    public sealed class UnitySynchronizationContext : SynchronizationContext
    {
        public static UnitySynchronizationContext CurrentContext;
        private readonly int m_MainThreadID;
        private readonly Queue<KeyValuePair<SendOrPostCallback, object>> _queue =
            new Queue<KeyValuePair<SendOrPostCallback, object>>();

        public UnitySynchronizationContext(int mainThreadId)
        {
            m_MainThreadID = mainThreadId;
        }

        public override void Post(SendOrPostCallback d, object state)
        {
            lock (_queue)
            {
                _queue.Enqueue(new KeyValuePair<SendOrPostCallback, object>(d, state));
            }
        }

        public static void ExecuteTasks()
        {
            UnitySynchronizationContext ctx = CurrentContext;
            if (ctx == null) return;
            while (true)
            {
                KeyValuePair<SendOrPostCallback, object> item;
                lock (ctx._queue)
                {
                    if (ctx._queue.Count == 0) break;
                    item = ctx._queue.Dequeue();
                }
                item.Key(item.Value);
            }
            if (global::GameState.s_instance != null && global::GameState.s_instance.PendingTicksRemaining > 0)
            {
                global::GameState.s_instance.PendingTicksRemaining--;
            }
        }
    }
}

public enum DemoSceneMode
{
    INVALID = 0,
    HUB = 3,
    GAMEPLAY = 4,
}

public enum DemoMatchState
{
    RUNNING = 2,
    COMPLETE = 3,
}

public sealed class SceneMgr
{
    public static SceneMgr s_instance;
    public int m_mode = (int)DemoSceneMode.HUB;
    public int m_nextMode = 0;
    public bool m_sceneLoaded = true;
    public bool m_transitioning = false;

    public int GetMode() { return m_mode; }
}

public sealed class DemoEntity
{
    public int EntityId;
    public string CardId;
    public string Name;
    public string Kind; // "minion" or "spell"
    public int Cost;
    public int Attack;
    public int Health;
    public bool Exhausted;
}

public sealed class GameState
{
    public static GameState s_instance;
    public string MatchUuid = "demo-match-epoch-001";
    public int StateTag = (int)DemoMatchState.RUNNING;
    public int Turn = 1;
    public int ManaAvailable = 3;
    public int ManaMax = 3;
    public int SelfHeroHp = 30;
    public int OppHeroHp = 6;
    public string Outcome = ""; // "", "win", "loss"
    public bool ThrowAfterDispatch = false;
    public int PendingTicksRemaining = 0;
    public List<DemoEntity> Hand = new List<DemoEntity>();
    public List<DemoEntity> FriendlyBoard = new List<DemoEntity>();
    public List<DemoEntity> EnemyBoard = new List<DemoEntity>();

    public static GameState CreateDefaultMatch(string matchUuid)
    {
        var gs = new GameState
        {
            MatchUuid = matchUuid,
            StateTag = (int)DemoMatchState.RUNNING,
            Turn = 1,
            ManaAvailable = 3,
            ManaMax = 3,
            SelfHeroHp = 30,
            OppHeroHp = 6,
            Outcome = "",
        };
        gs.Hand.Add(new DemoEntity { EntityId = 101, CardId = "DEMO_MINION_01", Name = "Vanguard Raider", Kind = "minion", Cost = 2, Attack = 3, Health = 2, Exhausted = false });
        gs.Hand.Add(new DemoEntity { EntityId = 102, CardId = "DEMO_SPELL_01", Name = "Arcane Bolt", Kind = "spell", Cost = 1, Attack = 3, Health = 0, Exhausted = false });
        gs.FriendlyBoard.Add(new DemoEntity { EntityId = 201, CardId = "DEMO_BOARD_01", Name = "Ready Striker", Kind = "minion", Cost = 2, Attack = 3, Health = 3, Exhausted = false });
        return gs;
    }

    public int GetTurn() { return Turn; }
    public bool IsRunning() { return StateTag == (int)DemoMatchState.RUNNING; }
}

public static class OwnedFixtureHost
{
    public static void Initialize()
    {
        var ctx = new UnityEngine.UnitySynchronizationContext(Thread.CurrentThread.ManagedThreadId);
        UnityEngine.UnitySynchronizationContext.CurrentContext = ctx;
        SynchronizationContext.SetSynchronizationContext(ctx);
        ResetIdleMenu();
    }

    public static void ResetIdleMenu()
    {
        SceneMgr.s_instance = new SceneMgr
        {
            m_mode = (int)DemoSceneMode.HUB,
            m_nextMode = 0,
            m_sceneLoaded = true,
            m_transitioning = false,
        };
        GameState.s_instance = null;
    }

    public static void ApplyMutation(string mutation)
    {
        if (mutation == "setup_idle_hub")
        {
            ResetIdleMenu();
        }
        else if (mutation == "setup_active_match")
        {
            SceneMgr.s_instance = new SceneMgr { m_mode = (int)DemoSceneMode.GAMEPLAY, m_sceneLoaded = true, m_transitioning = false };
            GameState.s_instance = GameState.CreateDefaultMatch("demo-match-epoch-active");
        }
        else if (mutation == "advance_turn_externally")
        {
            if (GameState.s_instance != null)
            {
                GameState.s_instance.Turn += 1;
                GameState.s_instance.ManaMax = Math.Min(10, GameState.s_instance.ManaMax + 1);
                GameState.s_instance.ManaAvailable = GameState.s_instance.ManaMax;
            }
        }
        else if (mutation == "arm_throw_after_dispatch")
        {
            if (GameState.s_instance != null)
            {
                GameState.s_instance.ThrowAfterDispatch = true;
            }
        }
        else if (mutation == "clear_throw_after_dispatch")
        {
            if (GameState.s_instance != null)
            {
                GameState.s_instance.ThrowAfterDispatch = false;
            }
        }
        else if (mutation == "scene_transition_begin")
        {
            SceneMgr.s_instance.m_transitioning = true;
        }
        else if (mutation == "scene_transition_end")
        {
            SceneMgr.s_instance.m_transitioning = false;
        }
        else
        {
            throw new ArgumentException("Unknown mutation: " + mutation);
        }
    }

    public static string ReadTruthJson()
    {
        int mode = SceneMgr.s_instance == null ? 0 : SceneMgr.s_instance.m_mode;
        bool hasGame = GameState.s_instance != null;
        int turn = hasGame ? GameState.s_instance.Turn : 0;
        int oppHp = hasGame ? GameState.s_instance.OppHeroHp : 0;
        return "{\"scene_raw\":" + mode + ",\"has_game\":" + (hasGame ? "true" : "false")
            + ",\"turn\":" + turn + ",\"opp_hp\":" + oppHp + "}";
    }
}
