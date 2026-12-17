"use client";

import Link from "next/link";
import { useRouter } from "next/navigation";
import { useState } from "react";

import { CATEGORIES, cropSrc, photoSrc, straightSrc, type Category, type PhotoDetail } from "@/lib/api";

const NO_CROP = "none";

// One photo to review: pick the category and a crop (or none), then approve or reject.
// Both decisions are saved with what the workers suggested, as training data.
export default function ReviewCard({ photo }: { photo: PhotoDetail }) {
  const router = useRouter();
  const [category, setCategory] = useState<Category | "">(photo.category ?? "");
  const [cropId, setCropId] = useState<string>(photo.crops[0]?.id ?? NO_CROP);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  // Keystone correction is for architecture only: moving a photo into or out of it
  // has to be straightened again before a crop is worth approving.
  const restraighten =
    photo.edited_at != null && category !== "" && (category === "architecture") !== (photo.category === "architecture");

  async function saveCategory() {
    setBusy(true);
    setError(null);
    const res = await fetch(`/api/photos/${photo.id}/category`, {
      method: "PUT",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({ category }),
    }).catch(() => null);
    if (!res?.ok) {
      setBusy(false);
      setError("Couldn't save");
      return;
    }
    // The crop worker takes a few seconds; then the new crops show up here.
    setTimeout(() => {
      setBusy(false);
      router.refresh();
    }, 4000);
  }

  async function send(action: "approve" | "reject") {
    setBusy(true);
    setError(null);
    const body =
      action === "approve" ? { category: category || null, crop_id: cropId === NO_CROP ? null : cropId } : {};
    const res = await fetch(`/api/photos/${photo.id}/${action}`, {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify(body),
    }).catch(() => null);
    setBusy(false);
    if (!res?.ok) {
      // 422 carries the reason (no category yet, a crop that was replaced).
      const detail = res?.status === 422 ? ((await res.json().catch(() => null))?.detail as unknown) : null;
      setError(typeof detail === "string" ? detail : "Couldn't save");
      return;
    }
    router.refresh();
  }

  const working = photo.status === "processing";
  const guess =
    photo.category_source === "model" && photo.category_confidence != null
      ? `${photo.category} guessed${photo.category_method === "llm" ? " by the AI" : ""}, ${Math.round(photo.category_confidence * 100)}%`
      : null;
  const straightened = photo.agent_log?.straighten;

  return (
    <article className="review-card">
      <header>
        <Link href={`/photos/${photo.id}`}>{photo.original_filename}</Link>
        {working && <span className="badge">workers not done</span>}
      </header>
      {photo.edited_at && (
        <p className="muted review-note">
          {photo.straighten_method === "agent" ? "Straightened by the AI" : "Straightened by line detection"}: rotation{" "}
          {Number(photo.roll_deg ?? 0).toFixed(1)}°, keystone {Number(photo.pitch_deg ?? 0).toFixed(1)}°, side{" "}
          {Number(photo.yaw_deg ?? 0).toFixed(1)}°
          {straightened?.reason ? `. ${straightened.reason}` : ""}
        </p>
      )}

      <div className="review-choices">
        {photo.crops.map((crop) => (
          <label key={crop.id} className={cropId === crop.id ? "picked" : undefined}>
            <input type="radio" name={`crop-${photo.id}`} checked={cropId === crop.id} onChange={() => setCropId(crop.id)} />
            {/* eslint-disable-next-line @next/next/no-img-element -- the API already serves sized JPEGs */}
            <img src={cropSrc(photo.id, crop.id, "thumb")} alt={`Crop ${crop.rank}`} />
            <span>
              #{crop.rank}
              {crop.method === "agent" ? "" : `, ${crop.score.toFixed(2)}`}
              {crop.fill_share > 0 && `, ${Math.max(1, Math.round(crop.fill_share * 100))}% generated`}
            </span>
            {crop.reason && <small className="crop-reason">{crop.reason}</small>}
          </label>
        ))}
        <label className={cropId === NO_CROP ? "picked" : undefined}>
          <input type="radio" name={`crop-${photo.id}`} checked={cropId === NO_CROP} onChange={() => setCropId(NO_CROP)} />
          {/* eslint-disable-next-line @next/next/no-img-element -- the API already serves sized JPEGs */}
          <img
            src={photo.edited_at ? straightSrc(photo.id, "thumb") : photoSrc(photo.id, "thumb")}
            alt="Uncropped"
          />
          <span>No crop</span>
        </label>
      </div>

      <footer>
        <select value={category} disabled={busy} onChange={(e) => setCategory(e.target.value as Category)}>
          <option value="" disabled>
            Category…
          </option>
          {CATEGORIES.map((c) => (
            <option key={c} value={c}>
              {c}
            </option>
          ))}
        </select>
        {guess && <span className="muted">{guess}</span>}
        <span className="review-actions">
          <button type="button" onClick={() => send("reject")} disabled={busy}>
            Reject
          </button>
          {restraighten ? (
            <button type="button" onClick={saveCategory} disabled={busy}>
              {busy ? "Straightening…" : `Straighten as ${category}`}
            </button>
          ) : (
            <button type="button" onClick={() => send("approve")} disabled={busy || !category}>
              Approve
            </button>
          )}
        </span>
      </footer>
      {error && <p className="status-error">{error}</p>}
    </article>
  );
}
