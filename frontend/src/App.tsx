export default function App() {
  return (
    <div className="min-h-screen bg-slate-950 text-slate-100 flex items-center justify-center p-6">
      <div className="max-w-xl rounded-2xl border border-slate-800 bg-slate-900/70 p-8 shadow-2xl">
        <div className="inline-flex items-center gap-2 rounded-full bg-cyan-500/10 px-3 py-1 text-xs font-medium text-cyan-400 border border-cyan-500/20 mb-4">
          SNH-AI-01 · Causal Digital Twin
        </div>
        <h1 className="text-3xl font-bold tracking-tight text-white">CausalTwin</h1>
        <p className="mt-2 text-sm text-slate-400">
          Dynamic causal discovery, Pearl do()-calculus simulation, and minimum-cost failure intervention engine.
        </p>
      </div>
    </div>
  );
}
