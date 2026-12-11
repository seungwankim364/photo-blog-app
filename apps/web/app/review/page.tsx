import Link from "next/link";

import { listReview, type PhotoDetail } from "@/lib/api";

import ReviewCard from "./ReviewCard";

export const dynamic = "force-dynamic";

export default async function ReviewPage() {
  let photos: PhotoDetail[];
  try {
    photos = await listReview();
  } catch {
    return (
      <main>
        <p className="muted">
          Couldn&apos;t load the review queue. Check the API on the <Link href="/status">status page</Link>.
        </p>
      </main>
    );
  }

  return (
    <main>
      <h1 className="section-label">Review ({photos.length})</h1>
      {photos.length === 0 ? (
        <p className="muted">
          Nothing waiting. <Link href="/upload">Upload photos</Link> and they show up here once the workers are done.
        </p>
      ) : (
        <div className="review-list">
          {/* A new edit replaces the crops, so the card starts over with the new ones. */}
          {photos.map((photo) => (
            <ReviewCard key={`${photo.id}-${photo.edited_at}`} photo={photo} />
          ))}
        </div>
      )}
    </main>
  );
}
