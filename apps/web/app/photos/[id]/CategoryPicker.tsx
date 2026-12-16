"use client";

import { useRouter } from "next/navigation";
import { useState } from "react";

import { CATEGORIES, type Category, type Photo } from "@/lib/api";

// Shows the category and how it was decided, and lets me correct it.
// A category I pick by hand becomes a labeled example the classifier learns from.
export default function CategoryPicker({ photo }: { photo: Photo }) {
  const router = useRouter();
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  async function call(url: string, init: RequestInit) {
    setBusy(true);
    setError(null);
    const res = await fetch(url, init).catch(() => null);
    if (!res?.ok) setError(res?.status === 503 ? "Analyze queue is not reachable" : "Couldn't save");
    setBusy(false);
    router.refresh();
  }

  function pick(category: Category) {
    return call(`/api/photos/${photo.id}/category`, {
      method: "PUT",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({ category }),
    });
  }

  return (
    <div className="category">
      <label>
        Category{" "}
        <select
          value={photo.category ?? ""}
          disabled={busy}
          onChange={(e) => pick(e.target.value as Category)}
        >
          {!photo.category && <option value="">not analyzed yet</option>}
          {CATEGORIES.map((c) => (
            <option key={c} value={c}>
              {c}
            </option>
          ))}
        </select>
      </label>
      <p className="muted" style={{ fontSize: "0.8rem", margin: "4px 0 0" }}>
        {describe(photo)}{" "}
        {photo.category_source !== "me" && (
          <button type="button" className="link" style={{ color: "inherit" }} disabled={busy}
            onClick={() => call(`/api/photos/${photo.id}/analyze`, { method: "POST" })}>
            {photo.category ? "Analyze again" : "Analyze"}
          </button>
        )}
      </p>
      {error && <p className="status-error">{error}</p>}
    </div>
  );
}

function describe(photo: Photo): string {
  if (photo.category_source === "me") return "Set by me, used as a training example.";
  if (!photo.category) return "Waiting for the analyze worker.";
  const how =
    photo.category_method === "knn" ? "from my labels" : photo.category_method === "llm" ? "by the AI (CLIP was unsure)" : "from CLIP";
  const sure = photo.category_confidence == null ? "" : `, ${Math.round(photo.category_confidence * 100)}% sure`;
  return `Guessed ${how}${sure}.`;
}
