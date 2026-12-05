import { useEffect, useRef, useState } from "react";
import { Pause, Radio, ShieldAlert } from "lucide-react";

interface StreamFrame {
  step: number;
  timestamp: string;
  failure_prob: number;
  events: string[];
  alert: boolean;
  recommended_action: string | null;
  headline_insight: string | null;
}

interface LiveStreamPanelProps {
  datasetId: string;
}

export function LiveStreamPanel({ datasetId }: LiveStreamPanelProps) {
  const [streaming, setStreaming] = useState(false);
  const [frames, setFrames] = useState<StreamFrame[]>([]);
  const [wsError, setWsError] = useState<string | null>(null);
  const wsRef = useRef<WebSocket | null>(null);

  useEffect(() => {
    setStreaming(false);
    setFrames([]);
    setWsError(null);
    if (wsRef.current) {
      wsRef.current.close();
      wsRef.current = null;
    }
  }, [datasetId]);

  useEffect(() => {
    if (!streaming) {
      if (wsRef.current) {
        wsRef.current.close();
        wsRef.current = null;
      }
      return;
    }

    const proto = window.location.protocol === "https:" ? "wss:" : "ws:";
    const wsUrl = `${proto}//${window.location.host}/api/v1/stream/telemetry/${encodeURIComponent(
      datasetId
    )}?start_step=245&interval_ms=350&max_frames=120`;

    const ws = new WebSocket(wsUrl);
    wsRef.current = ws;
    setWsError(null);

    ws.onmessage = (event) => {
      try {
        const frame = JSON.parse(event.data as string) as StreamFrame;
        setFrames((prev) => [...prev.slice(-24), frame]);
      } catch {
        // Ignore malformed frame
      }
    };

    ws.onerror = () => {
      setWsError("WebSocket stream disconnected.");
      setStreaming(false);
    };

    ws.onclose = () => {
      setStreaming(false);
    };

    return () => {
      ws.close();
    };
  }, [streaming, datasetId]);

  const latest = frames[frames.length - 1] ?? null;

  return (
    <section className="rounded-2xl border border-slate-800 bg-slate-900/70 p-4 shadow-sm space-y-3">
      <div className="flex items-center justify-between gap-2">
        <div className="flex items-center gap-2">
          <Radio
            className={`h-4 w-4 ${streaming ? "text-emerald-400 animate-pulse" : "text-slate-400"}`}
          />
          <div>
            <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-200">
              Live Digital Twin Stream
            </h3>
            <p className="text-[11px] text-slate-400">
              WebSocket playback across regime transition with automatic root-cause alerts
            </p>
          </div>
        </div>

        <button
          type="button"
          onClick={() => {
            if (!streaming) setFrames([]);
            setStreaming((s) => !s);
          }}
          className={`inline-flex items-center gap-1.5 rounded-xl px-3 py-1.5 text-xs font-semibold transition ${
            streaming
              ? "bg-rose-500/20 text-rose-300 border border-rose-500/40"
              : "bg-emerald-500 text-slate-950 hover:bg-emerald-400"
          }`}
        >
          {streaming ? <Pause className="h-3.5 w-3.5" /> : <Radio className="h-3.5 w-3.5" />}
          {streaming ? "Pause Stream" : "Start Live Stream"}
        </button>
      </div>

      {wsError && <p className="text-[11px] text-rose-300">{wsError}</p>}

      {latest && (
        <div
          className={`rounded-xl border p-3 text-xs space-y-1 ${
            latest.alert
              ? "border-rose-500/40 bg-rose-500/10"
              : "border-slate-800 bg-slate-950/70"
          }`}
        >
          <div className="flex items-center justify-between">
            <span className="font-mono text-slate-200">
              Step #{latest.step} · Risk {(latest.failure_prob * 100).toFixed(1)}%
            </span>
            {latest.alert && (
              <span className="inline-flex items-center gap-1 rounded-full bg-rose-500/25 px-2 py-0.5 text-[10px] font-bold text-rose-200">
                <ShieldAlert className="h-3 w-3" />
                AUTO-DIAGNOSE ALERT
              </span>
            )}
          </div>
          {latest.recommended_action && (
            <p className="text-[11px] text-emerald-300">
              Recommended mitigation: {latest.recommended_action}
            </p>
          )}
        </div>
      )}
    </section>
  );
}
