// Server-side calls go straight to the API.
// Locally this is http://localhost:8000, on EKS it will be the in-cluster service URL.
export const API_INTERNAL_URL = process.env.API_INTERNAL_URL ?? "http://localhost:8000";

export type Health = {
  // Did the API answer at all? Kept separate from readiness, so a missing
  // database doesn't look like the API itself is down.
  apiReachable: boolean;
  ready: boolean;
  database?: string;
  pgvector?: boolean;
};

export const CATEGORIES = ["architecture", "nature", "art", "daily"] as const;
export type Category = (typeof CATEGORIES)[number];

export type Status = "processing" | "review" | "published" | "rejected";

export type Photo = {
  id: string;
  original_filename: string;
  content_type: string;
  size_bytes: number;
  width: number | null;
  height: number | null;
  taken_at: string | null;
  camera_make: string | null;
  camera_model: string | null;
  lens_model: string | null;
  focal_length_mm: number | null;
  focal_35mm: number | null;
  aperture: number | null;
  shutter: string | null;
  iso: number | null;
  category: Category | null;
  // "model": the analyze worker guessed it. "me": I set it, so it's a k-NN example.
  category_source: "model" | "me" | null;
  category_confidence: number | null;
  category_method: "knn" | "zero_shot" | "llm" | null;
  status: Status;
  // What the blog shows: this crop, or the straightened photo when there's none.
  chosen_crop: Crop | null;
  reviewed_at: string | null;
  created_at: string;
};

// A 4:5 crop the crop worker suggested, in pixels of the straightened photo.
export type Crop = {
  id: string;
  rank: number;
  x: number;
  y: number;
  w: number;
  h: number;
  score: number;
  scores: Record<string, number>;
  reason: string | null; // from the compose agent
  method: "agent" | "rules";
};

// One agent's record for a photo. Only the fields the pages show.
export type AgentEntry = { reason?: string; error?: string; turns?: number; model?: string };

export type PhotoDetail = Photo & {
  exif_raw: Record<string, unknown>;
  roll_deg: number | null;
  pitch_deg: number | null;
  yaw_deg: number | null;
  edited_at: string | null;
  straighten_method: "agent" | "rules" | null;
  agent_log: { classify?: AgentEntry; straighten?: AgentEntry; compose?: AgentEntry };
  crops: Crop[];
};

export type PostSummary = {
  id: string;
  slug: string;
  title: string;
  published: boolean;
  published_at: string | null;
  created_at: string;
  updated_at: string;
  photo_count: number;
  cover: Photo | null;
};

export type PostPhoto = { position: number; caption: string | null; photo: Photo };

export type PostDetail = PostSummary & { body: string; photos: PostPhoto[] };

export type ImageSize = "thumb" | "display" | "original";

/** Image URL for the browser. It goes through this app's /api proxy, because the
 *  browser can't reach API_INTERNAL_URL once the API is inside the cluster. */
export function photoSrc(id: string, size: ImageSize): string {
  return `/api/photos/${id}/file?size=${size}`;
}

export function straightSrc(id: string, size: ImageSize): string {
  return `/api/photos/${id}/straight/file?size=${size}`;
}

export function cropSrc(photoId: string, cropId: string, size: ImageSize): string {
  return `/api/photos/${photoId}/crops/${cropId}/file?size=${size}`;
}

export async function getHealth(): Promise<Health> {
  try {
    // /health/ready answers 503 when not ready, and still sends a JSON body.
    const res = await fetch(`${API_INTERNAL_URL}/health/ready`, { cache: "no-store" });
    const body = (await res.json()) as { status: string; database?: string; pgvector?: boolean };
    return {
      apiReachable: true,
      ready: body.status === "ok",
      database: body.database,
      pgvector: body.pgvector,
    };
  } catch {
    return { apiReachable: false, ready: false };
  }
}

/** Published photos unless `status` says otherwise. */
export async function listPhotos({
  limit = 200,
  category,
  status,
}: { limit?: number; category?: Category; status?: Status | "all" } = {}): Promise<Photo[]> {
  const params = new URLSearchParams({ limit: String(limit) });
  if (category) params.set("category", category);
  if (status) params.set("status", status);
  const res = await fetch(`${API_INTERNAL_URL}/photos?${params}`, { cache: "no-store" });
  if (!res.ok) throw new Error(`GET /photos failed: ${res.status}`);
  return res.json();
}

/** Photos waiting for my review, oldest upload first. */
export async function listReview(): Promise<PhotoDetail[]> {
  const res = await fetch(`${API_INTERNAL_URL}/photos/review?limit=200`, { cache: "no-store" });
  if (!res.ok) throw new Error(`GET /photos/review failed: ${res.status}`);
  return res.json();
}

/** Size of what `display` shows: the chosen crop once published, else the photo. */
export function displaySize(photo: Photo): { width?: number; height?: number } {
  if (photo.status === "published" && photo.chosen_crop) {
    return { width: photo.chosen_crop.w, height: photo.chosen_crop.h };
  }
  return { width: photo.width ?? undefined, height: photo.height ?? undefined };
}

/** null when the photo doesn't exist, so the page can show a 404. */
export async function getPhoto(id: string): Promise<PhotoDetail | null> {
  const res = await fetch(`${API_INTERNAL_URL}/photos/${encodeURIComponent(id)}`, {
    cache: "no-store",
  });
  // 422 means the id isn't a valid UUID, which is also "no such photo".
  if (res.status === 404 || res.status === 422) return null;
  if (!res.ok) throw new Error(`GET /photos/${id} failed: ${res.status}`);
  return res.json();
}

/** Drafts are left out unless asked for. Login comes later, so for now anyone can ask. */
export async function listPosts({ drafts = false } = {}): Promise<PostSummary[]> {
  const res = await fetch(`${API_INTERNAL_URL}/posts?include_drafts=${drafts}`, { cache: "no-store" });
  if (!res.ok) throw new Error(`GET /posts failed: ${res.status}`);
  return res.json();
}

export async function getPost(slug: string, { drafts = false } = {}): Promise<PostDetail | null> {
  const res = await fetch(
    `${API_INTERNAL_URL}/posts/${encodeURIComponent(slug)}?include_drafts=${drafts}`,
    { cache: "no-store" },
  );
  if (res.status === 404) return null;
  if (!res.ok) throw new Error(`GET /posts/${slug} failed: ${res.status}`);
  return res.json();
}
