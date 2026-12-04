import { useState, type FormEvent } from "react";
import { Upload, X } from "lucide-react";
import { api } from "../api/client";
import type { DatasetSummary } from "../types/causal";

interface CsvUploadModalProps {
  open: boolean;
  onClose: () => void;
  onUploaded: (summary: DatasetSummary) => Promise<void>;
}

export function CsvUploadModal({ open, onClose, onUploaded }: CsvUploadModalProps) {
  const [file, setFile] = useState<File | null>(null);
  const [datasetId, setDatasetId] = useState("custom_telemetry");
  const [title, setTitle] = useState("Custom System Twin");
  const [targetNode, setTargetNode] = useState("failure_prob");
  const [controllableCols, setControllableCols] = useState("");
  const [eventCol, setEventCol] = useState("");
  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState<string | null>(null);

  if (!open) return null;

  async function handleSubmit(e: FormEvent) {
    e.preventDefault();
    if (!file) {
      setError("Please select a CSV telemetry file.");
      return;
    }
    setSubmitting(true);
    setError(null);
    try {
      const formData = new FormData();
      formData.append("file", file);
      formData.append("dataset_id", datasetId.trim() || "custom_telemetry");
      formData.append("title", title.trim() || "Custom System Twin");
      formData.append("target_node", targetNode.trim());
      formData.append("controllable_cols", controllableCols);
      if (eventCol.trim()) formData.append("event_col", eventCol.trim());
      const summary = await api.uploadCsv(formData);
      await onUploaded(summary);
      onClose();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to ingest CSV file");
    } finally {
      setSubmitting(false);
    }
  }

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-slate-950/80 backdrop-blur-sm p-4">
      <div className="w-full max-w-lg rounded-2xl border border-slate-800 bg-slate-900 p-6 shadow-2xl">
        <div className="flex items-center justify-between border-b border-slate-800 pb-3">
          <div className="flex items-center gap-2">
            <Upload className="h-4 w-4 text-cyan-400" />
            <h2 className="text-base font-semibold text-white">Ingest Custom Telemetry CSV</h2>
          </div>
          <button
            type="button"
            onClick={onClose}
            className="rounded-lg p-1 text-slate-400 hover:bg-slate-800 hover:text-white"
          >
            <X className="h-4 w-4" />
          </button>
        </div>

        <form onSubmit={handleSubmit} className="mt-4 space-y-3 text-sm">
          <div>
            <label className="block text-xs font-medium text-slate-300 mb-1">CSV File</label>
            <input
              type="file"
              accept=".csv,text/csv"
              onChange={(e) => setFile(e.target.files?.[0] ?? null)}
              className="w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-xs text-slate-200 file:mr-3 file:rounded-md file:border-0 file:bg-cyan-500/20 file:px-2.5 file:py-1 file:text-cyan-300"
            />
          </div>

          <div className="grid grid-cols-2 gap-3">
            <div>
              <label className="block text-xs font-medium text-slate-300 mb-1">Dataset ID</label>
              <input
                value={datasetId}
                onChange={(e) => setDatasetId(e.target.value)}
                className="w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-xs text-slate-100 focus:border-cyan-500 focus:outline-none"
                required
              />
            </div>
            <div>
              <label className="block text-xs font-medium text-slate-300 mb-1">
                Failure Target Column
              </label>
              <input
                value={targetNode}
                onChange={(e) => setTargetNode(e.target.value)}
                className="w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-xs text-slate-100 focus:border-cyan-500 focus:outline-none"
                required
              />
            </div>
          </div>

          <div>
            <label className="block text-xs font-medium text-slate-300 mb-1">Display Title</label>
            <input
              value={title}
              onChange={(e) => setTitle(e.target.value)}
              className="w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-xs text-slate-100 focus:border-cyan-500 focus:outline-none"
            />
          </div>

          <div className="grid grid-cols-2 gap-3">
            <div>
              <label className="block text-xs font-medium text-slate-300 mb-1">
                Controllable Columns (comma-separated)
              </label>
              <input
                value={controllableCols}
                onChange={(e) => setControllableCols(e.target.value)}
                placeholder="feed_rate, pressure"
                className="w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-xs text-slate-100 focus:border-cyan-500 focus:outline-none"
              />
            </div>
            <div>
              <label className="block text-xs font-medium text-slate-300 mb-1">
                Event Column (optional)
              </label>
              <input
                value={eventCol}
                onChange={(e) => setEventCol(e.target.value)}
                placeholder="event_type"
                className="w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-xs text-slate-100 focus:border-cyan-500 focus:outline-none"
              />
            </div>
          </div>

          {error && (
            <div className="rounded-lg border border-rose-500/40 bg-rose-500/10 px-3 py-2 text-xs text-rose-300">
              {error}
            </div>
          )}

          <div className="flex justify-end gap-2 pt-2">
            <button
              type="button"
              onClick={onClose}
              className="rounded-lg border border-slate-700 px-3.5 py-2 text-xs font-medium text-slate-300 hover:bg-slate-800"
            >
              Cancel
            </button>
            <button
              type="submit"
              disabled={submitting}
              className="rounded-lg bg-cyan-500 px-4 py-2 text-xs font-semibold text-slate-950 hover:bg-cyan-400 disabled:opacity-60"
            >
              {submitting ? "Ingesting..." : "Ingest & Discover DAG"}
            </button>
          </div>
        </form>
      </div>
    </div>
  );
}
