import { useEffect, useMemo, useRef, useState } from "react";
import { notify } from "../../notifications";
import "./ImageToolsPage.css";

type OutputFormat = "image/png" | "image/jpeg" | "image/webp";

interface ImageDetails {
  width: number;
  height: number;
  url: string;
}

function formatBytes(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

function loadImage(file: File): Promise<ImageDetails> {
  return new Promise((resolve, reject) => {
    const url = URL.createObjectURL(file);
    const image = new Image();
    image.onload = () => resolve({ width: image.naturalWidth, height: image.naturalHeight, url });
    image.onerror = () => {
      URL.revokeObjectURL(url);
      reject(new Error("This image could not be opened."));
    };
    image.src = url;
  });
}

export function ImageToolsPage() {
  const [file, setFile] = useState<File | null>(null);
  const [details, setDetails] = useState<ImageDetails | null>(null);
  const [width, setWidth] = useState(0);
  const [height, setHeight] = useState(0);
  const [keepRatio, setKeepRatio] = useState(true);
  const [format, setFormat] = useState<OutputFormat>("image/png");
  const [quality, setQuality] = useState(0.9);
  const [resultUrl, setResultUrl] = useState<string | null>(null);
  const [resultName, setResultName] = useState("");
  const [error, setError] = useState<string | null>(null);
  const sourceUrlRef = useRef<string | null>(null);
  const resultUrlRef = useRef<string | null>(null);

  useEffect(() => {
    if (error) notify(error, "error");
  }, [error]);

  useEffect(() => () => {
    if (sourceUrlRef.current) URL.revokeObjectURL(sourceUrlRef.current);
    if (resultUrlRef.current) URL.revokeObjectURL(resultUrlRef.current);
  }, []);

  const extension = format === "image/jpeg" ? "jpg" : format.slice("image/".length);
  const sourceFormat = useMemo(() => {
    if (!file) return "—";
    const subtype = file.type.split("/")[1]?.toUpperCase();
    return subtype === "JPEG" ? "JPEG" : subtype || "Unknown";
  }, [file]);

  const selectFile = async (selected: File | undefined) => {
    if (!selected) return;
    setError(null);
    setResultUrl((current) => {
      if (current) URL.revokeObjectURL(current);
      resultUrlRef.current = null;
      return null;
    });
    try {
      const loaded = await loadImage(selected);
      setDetails((current) => {
        if (current) URL.revokeObjectURL(current.url);
        sourceUrlRef.current = loaded.url;
        return loaded;
      });
      setFile(selected);
      setWidth(loaded.width);
      setHeight(loaded.height);
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : "Could not read this image.");
    }
  };

  const updateWidth = (nextWidth: number) => {
    setWidth(nextWidth);
    if (keepRatio && details && nextWidth > 0) {
      setHeight(Math.max(1, Math.round(nextWidth * details.height / details.width)));
    }
  };

  const updateHeight = (nextHeight: number) => {
    setHeight(nextHeight);
    if (keepRatio && details && nextHeight > 0) {
      setWidth(Math.max(1, Math.round(nextHeight * details.width / details.height)));
    }
  };

  const convert = async () => {
    if (!file || !details || width < 1 || height < 1 || width > 16384 || height > 16384) {
      setError("Choose an image and enter dimensions between 1 and 16,384 pixels.");
      return;
    }
    setError(null);
    try {
      const image = new Image();
      image.src = details.url;
      await image.decode();
      const canvas = document.createElement("canvas");
      canvas.width = width;
      canvas.height = height;
      const context = canvas.getContext("2d");
      if (!context) throw new Error("Image processing is unavailable in this window.");
      if (format === "image/jpeg") {
        context.fillStyle = "#ffffff";
        context.fillRect(0, 0, width, height);
      }
      context.drawImage(image, 0, 0, width, height);
      const blob = await new Promise<Blob>((resolve, reject) => {
        canvas.toBlob(
          (value) => value ? resolve(value) : reject(new Error("Could not export this image.")),
          format,
          format === "image/png" ? undefined : quality,
        );
      });
      const nextUrl = URL.createObjectURL(blob);
      setResultUrl((current) => {
        if (current) URL.revokeObjectURL(current);
        resultUrlRef.current = nextUrl;
        return nextUrl;
      });
      setResultName(`${file.name.replace(/\.[^.]+$/, "")}-${width}x${height}.${extension}`);
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : "Image conversion failed.");
    }
  };

  return (
    <section className="image-tools-page">
      <div className="image-tools-heading">
        <span className="image-tools-private">Processed locally</span>
      </div>

      <div className="image-tools-grid">
        <section className="image-tool-card">
          <div className="image-tool-title"><span>01</span><div><h2>Image inspector</h2><p>Choose a PNG, JPEG, or WebP image.</p></div></div>
          <label className="image-tool-dropzone">
            <input accept="image/png,image/jpeg,image/webp" onChange={(event) => void selectFile(event.currentTarget.files?.[0])} type="file" />
            <span className="image-tool-upload-icon">↑</span>
            <strong>{file ? "Choose another image" : "Choose an image"}</strong>
            <small>PNG · JPEG · WebP</small>
          </label>
          {file && details && (
            <>
              <img className="image-tool-preview" src={details.url} alt="Selected source preview" />
              <dl className="image-tool-metadata">
                <div><dt>File</dt><dd title={file.name}>{file.name}</dd></div>
                <div><dt>Dimensions</dt><dd>{details.width} × {details.height} px</dd></div>
                <div><dt>Format</dt><dd>{sourceFormat}</dd></div>
                <div><dt>File size</dt><dd>{formatBytes(file.size)}</dd></div>
              </dl>
            </>
          )}
        </section>

        <section className="image-tool-card">
          <div className="image-tool-title"><span>02</span><div><h2>Resize & convert</h2><p>Export a new copy with custom dimensions and format.</p></div></div>
          {!file ? <div className="image-tool-empty">Choose an image to unlock resize and export settings.</div> : (
            <div className="image-tool-controls">
              <div className="image-tool-dimensions">
                <label>Width <input max="16384" min="1" onChange={(event) => updateWidth(Number(event.currentTarget.value))} type="number" value={width} /></label>
                <span>×</span>
                <label>Height <input max="16384" min="1" onChange={(event) => updateHeight(Number(event.currentTarget.value))} type="number" value={height} /></label>
              </div>
              <label className="image-tool-checkbox"><input checked={keepRatio} onChange={(event) => setKeepRatio(event.currentTarget.checked)} type="checkbox" /> Keep aspect ratio</label>
              <label className="image-tool-select">Output format<select onChange={(event) => setFormat(event.currentTarget.value as OutputFormat)} value={format}><option value="image/png">PNG</option><option value="image/jpeg">JPEG</option><option value="image/webp">WebP</option></select></label>
              {format !== "image/png" && <label className="image-tool-quality">Quality <span>{Math.round(quality * 100)}%</span><input max="1" min="0.1" onChange={(event) => setQuality(Number(event.currentTarget.value))} step="0.05" type="range" value={quality} /></label>}
              <button className="image-tool-primary" onClick={() => void convert()} type="button">Create resized copy</button>
            </div>
          )}
          {resultUrl && (
            <div className="image-tool-result">
              <img src={resultUrl} alt="Converted image preview" />
              <div><strong>{resultName}</strong><a download={resultName} href={resultUrl}>Download copy</a></div>
            </div>
          )}
        </section>
      </div>
      <div className="image-tools-note"><strong>More tools to consider</strong><span>Crop and rotate, background removal, and upscaling are good next additions. Image-to-Image generation is already available in the Generate page.</span></div>
    </section>
  );
}
