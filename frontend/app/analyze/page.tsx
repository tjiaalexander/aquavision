"use client";
import { useEffect, useState } from "react";
import Results from "@/components/Results";
import { api, Result } from "@/lib/api";
export default function Analyze() {
  const [file, setFile] = useState<File>(); const [preview, setPreview] = useState("");
  const [busy, setBusy] = useState(false); const [error, setError] = useState(""); const [result, setResult] = useState<Result>();
  useEffect(() => { if (!file) return; const u = URL.createObjectURL(file); setPreview(u); return () => URL.revokeObjectURL(u); }, [file]);
  function pick(f?: File) {
    if (!f) return;
    if (!["image/jpeg", "image/png", "image/webp"].includes(f.type) || f.size > 10 * 1024 * 1024) return setError("Pilih JPG, PNG, atau WEBP maksimal 10 MB.");
    setError(""); setResult(undefined); setFile(f);
  }
  async function submit(e: React.FormEvent<HTMLFormElement>) {
    e.preventDefault(); const body = new FormData(e.currentTarget); body.set("file", file!);
    setBusy(true); setError(""); setResult(undefined);
    try { setResult(await api<Result>("/api/segment", { method: "POST", body })); }
    catch (err) { setError((err as Error).message); } finally { setBusy(false); }
  }
  return (<>
    <h2>Analisis citra</h2>
    <form onSubmit={submit} className="card grid md:grid-cols-2 gap-5">
      <label onDragOver={e => e.preventDefault()} onDrop={e => { e.preventDefault(); pick(e.dataTransfer.files[0]); }}
        className="border-2 border-dashed border-ocean rounded-xl p-6 text-center cursor-pointer">
        {preview ? <img src={preview} alt="Pratinjau" className="max-h-72 mx-auto" /> : "Seret gambar ke sini atau klik untuk memilih"}
        <input type="file" accept="image/*" className="sr-only" onChange={e => pick(e.target.files?.[0])} />
      </label>
      <div className="space-y-4">
        <label className="block">Lingkungan<select name="environment" className="field"><option value="river">Sungai</option><option value="marine">Laut</option></select></label>
        <label className="block">Metode<select name="method" className="field"><option value="kmeans">K-Means</option><option value="otsu">Otsu</option><option value="unet">U-Net</option></select></label>
        <label className="block">Kanal untuk Otsu<select name="color_space" className="field"><option value="hsv">HSV (saturasi)</option><option value="gray">Grayscale</option></select></label>
        <button className="btn" disabled={!file || busy}>{busy ? "Memproses…" : "Process Image"}</button>
        {error && <p role="alert" className="text-red-700">{error}</p>}
      </div>
    </form>
    {result && <Results key={result.id} r={result} />}
  </>);
}
