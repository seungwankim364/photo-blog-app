"use client";

import { useRouter } from "next/navigation";
import { useState } from "react";

import { cropSrc, straightSrc, type PhotoDetail } from "@/lib/api";

function degrees(value: number | null): string {
  if (value == null || value === 0) return "none";
  return `${value > 0 ? "+" : ""}${value.toFixed(1)}°`;
}

// What the crop worker did: the straightened photo and its crop suggestions, each in its own ratio.
// The one I picked in review is marked; picking happens on /review.
export default function Edits({ photo }: { photo: PhotoDetail }) {
  const router = useRouter();
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  async function rerun() {
    setBusy(true);
    setError(null);
    const res = await fetch(`/api/photos/${photo.id}/edit`, { method: "POST" }).catch(() => null);
    if (!res?.ok) setError(res?.status === 503 ? "Crop queue is not reachable" : "Couldn't start");
    setBusy(false);
    // The worker takes a few seconds; refreshing later shows the new result.
    setTimeout(() => router.refresh(), 4000);
  }

  return (
    <section className="edits">
      <div className="edits-head">
        <h2>Edits</h2>
        <button type="button" onClick={rerun} disabled={busy}>
          {busy ? "Queued…" : photo.edited_at ? "Edit again" : "Edit now"}
        </button>
      </div>
      {error && <p className="status-error">{error}</p>}

      {!photo.edited_at ? (
        <p className="muted">Not edited yet. The straighten and compose workers pick it up after the category is set.</p>
      ) : (
        <>
          <p className="muted">
            Rotation {degrees(photo.roll_deg)}, keystone {degrees(photo.pitch_deg)}, side {degrees(photo.yaw_deg)}, by{" "}
            {photo.straighten_method === "agent" ? "the AI" : "line detection"}
            {photo.agent_log?.straighten?.reason ? `. ${photo.agent_log.straighten.reason}` : ""}
            {photo.agent_log?.straighten?.error ? ` (the AI failed: ${photo.agent_log.straighten.error})` : ""}
          </p>
          <div className="edits-grid">
            <figure>
              {/* eslint-disable-next-line @next/next/no-img-element -- the API already serves sized JPEGs */}
              <img src={straightSrc(photo.id, "thumb")} alt="Straightened" />
              <figcaption>Straightened</figcaption>
            </figure>
            {photo.crops.map((crop) => (
              <figure key={crop.id} className={photo.chosen_crop?.id === crop.id ? "chosen" : undefined}>
                <a href={cropSrc(photo.id, crop.id, "original")} target="_blank" rel="noreferrer">
                  {/* eslint-disable-next-line @next/next/no-img-element -- the API already serves sized JPEGs */}
                  <img src={cropSrc(photo.id, crop.id, "thumb")} alt={`Crop ${crop.rank}`} />
                </a>
                <figcaption title={Object.entries(crop.scores).map(([k, v]) => `${k} ${v.toFixed(2)}`).join(", ")}>
                  #{crop.rank}, {crop.method === "agent" ? "AI" : `score ${crop.score.toFixed(2)}`}
                  {crop.fill_share > 0 && `, ${Math.max(1, Math.round(crop.fill_share * 100))}% generated`}
                  {photo.chosen_crop?.id === crop.id && " (on the blog)"}
                  {crop.reason && <span className="crop-reason">{crop.reason}</span>}
                </figcaption>
              </figure>
            ))}
          </div>
        </>
      )}
    </section>
  );
}
