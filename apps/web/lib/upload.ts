// Uploads one photo. With S3 the file goes straight from the browser to S3:
//   1. POST /api/uploads           -> a presigned URL for this one file
//   2. PUT the file to that URL    -> S3 (LocalStack locally), not through our servers
//   3. POST /api/uploads/complete  -> the API reads the file and creates the photo
// With the local folder (API answers 501 to step 1) it falls back to POST /api/photos.

export type UploadStage = "preparing" | "uploading" | "processing";

type Ticket = { key: string; upload_url: string; headers: Record<string, string> };

export class UploadError extends Error {}

// Chrome and Firefox often leave file.type empty for HEIC, so fall back to the extension.
const BY_EXTENSION: Record<string, string> = {
  jpg: "image/jpeg",
  jpeg: "image/jpeg",
  png: "image/png",
  heic: "image/heic",
  heif: "image/heif",
};

function contentTypeOf(file: File): string | null {
  if (file.type && Object.values(BY_EXTENSION).includes(file.type)) return file.type;
  const ext = file.name.split(".").pop()?.toLowerCase() ?? "";
  return BY_EXTENSION[ext] ?? null;
}

export async function uploadPhoto(file: File, onStage: (s: UploadStage) => void): Promise<string> {
  const contentType = contentTypeOf(file);
  if (!contentType) throw new UploadError("Use JPEG, HEIC or PNG");

  onStage("preparing");
  const res = await fetch("/api/uploads", {
    method: "POST",
    headers: { "content-type": "application/json" },
    body: JSON.stringify({ filename: file.name, content_type: contentType, size_bytes: file.size }),
  });
  if (res.status === 501) return uploadThroughApi(file, onStage);
  const ticket = (await readJson(res)) as Ticket;

  onStage("uploading");
  let put: Response;
  try {
    put = await fetch(ticket.upload_url, { method: "PUT", headers: ticket.headers, body: file });
  } catch {
    // A CORS block or an unreachable S3 both end up here.
    throw new UploadError("Couldn't reach storage. Check that LocalStack is running");
  }
  if (!put.ok) throw new UploadError(`Storage refused the upload (${put.status})`);

  onStage("processing");
  const done = await fetch("/api/uploads/complete", {
    method: "POST",
    headers: { "content-type": "application/json" },
    body: JSON.stringify({ key: ticket.key, filename: file.name }),
  });
  return ((await readJson(done)) as { id: string }).id;
}

async function uploadThroughApi(file: File, onStage: (s: UploadStage) => void): Promise<string> {
  onStage("uploading");
  const body = new FormData();
  body.append("file", file);
  const res = await fetch("/api/photos", { method: "POST", body });
  return ((await readJson(res)) as { id: string }).id;
}

/** The JSON body, or an UploadError with the API's message. */
async function readJson(res: Response): Promise<unknown> {
  const json = await res.json().catch(() => ({}));
  if (res.ok) return json;
  const detail = (json as { detail?: unknown }).detail;
  if (typeof detail === "string") throw new UploadError(detail);
  if (res.status === 413) throw new UploadError("File too large");
  throw new UploadError(`Upload failed (${res.status})`);
}
