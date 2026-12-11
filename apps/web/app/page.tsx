import Link from "next/link";

import { CATEGORIES, listPhotos, photoSrc, type Category, type Photo } from "@/lib/api";
import { formatCamera, formatDate } from "@/lib/format";

// Render on every request, so new uploads show up right away.
export const dynamic = "force-dynamic";

export default async function Gallery({ searchParams }: { searchParams: Promise<{ category?: string }> }) {
  const { category: raw } = await searchParams;
  const category = CATEGORIES.includes(raw as Category) ? (raw as Category) : undefined;

  let photos: Photo[];
  try {
    photos = await listPhotos({ category });
  } catch {
    return (
      <main>
        <p className="muted">
          Couldn&apos;t load photos. Check the API on the <Link href="/status">status page</Link>.
        </p>
      </main>
    );
  }

  const filters = (
    <nav className="filters">
      <Link href="/" aria-current={!category ? "page" : undefined}>All</Link>
      {CATEGORIES.map((c) => (
        <Link key={c} href={`/?category=${c}`} aria-current={category === c ? "page" : undefined}>
          {c}
        </Link>
      ))}
    </nav>
  );

  if (photos.length === 0) {
    return (
      <main>
        {filters}
        <p className="muted">
          {category ? `No ${category} photos yet.` : "No photos yet."} New uploads show up here once you approve
          them in <Link href="/review">Review</Link>.
        </p>
      </main>
    );
  }

  return (
    <main>
      {filters}
      <div className="gallery">
        {photos.map((photo) => {
          const caption = [formatDate(photo.taken_at), formatCamera(photo.camera_make, photo.camera_model)]
            .filter(Boolean)
            .join(", ");
          return (
            <Link key={photo.id} href={`/photos/${photo.id}`} className="tile">
              {/* eslint-disable-next-line @next/next/no-img-element -- the API already serves sized JPEGs */}
              <img src={photoSrc(photo.id, "thumb")} alt={caption || photo.original_filename} loading="lazy" />
              {caption && <div className="tile-caption">{caption}</div>}
            </Link>
          );
        })}
      </div>
    </main>
  );
}
