"use client";

import { useState, useCallback } from "react";
import { useDropzone } from "react-dropzone";
import {
  Upload,
  FileText,
  File,
  X,
  CheckCircle,
  AlertCircle,
  Loader2,
} from "lucide-react";
import type { UploadedDocument } from "../page";

interface Props {
  documents: UploadedDocument[];
  onUpload: (doc: UploadedDocument, oldId?: string) => void;
  onRemove: (id: string) => void;
}

const ACCEPTED_TYPES: Record<string, string[]> = {
  "application/pdf": [".pdf"],
  "application/vnd.openxmlformats-officedocument.wordprocessingml.document": [".docx"],
  "text/plain": [".txt"],
  "text/markdown": [".md"],
};

const EXT_COLORS: Record<string, string> = {
  pdf:  "#ef4444",
  docx: "#3b82f6",
  txt:  "#10b981",
  md:   "#8b5cf6",
};

function formatBytes(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1048576) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / 1048576).toFixed(1)} MB`;
}

function getExt(name: string): string {
  return name.split(".").pop()?.toLowerCase() ?? "file";
}

function DocIcon({ name }: { name: string }) {
  const ext = getExt(name);
  const color = EXT_COLORS[ext] ?? "#6b6b85";
  return (
    <div
      className="w-9 h-9 rounded-lg flex items-center justify-center flex-shrink-0 text-xs font-bold border"
      style={{ background: `${color}22`, color, borderColor: `${color}44` }}
    >
      {ext.toUpperCase().slice(0, 4)}
    </div>
  );
}

export default function DocumentUpload({ documents, onUpload, onRemove }: Props) {
  const [uploading, setUploading] = useState(false);

  const uploadFile = async (file: File) => {
    const id = `doc-${Date.now()}-${Math.random().toString(36).slice(2)}`;
    const newDoc: UploadedDocument = {
      id,
      name: file.name,
      type: getExt(file.name),
      size: file.size,
      uploadedAt: new Date(),
      status: "uploading",
    };
    onUpload(newDoc);

    try {
      const formData = new FormData();
      formData.append("file", file);
      const backendUrl = process.env.NEXT_PUBLIC_BACKEND_URL || "http://localhost:8000";
      const response = await fetch(`${backendUrl}/documents/upload`, {
        method: "POST",
        body: formData,
      });
      
      if (!response.ok) {
        const errData = await response.json().catch(() => ({}));
        throw new Error(errData.detail || `Upload failed: ${response.statusText}`);
      }
      
      const data = await response.json();
      
      // Update the document with the real backend ID
      onUpload({ ...newDoc, id: data.id, status: "ready" }, id);
    } catch (error) {
      console.error("Upload error:", error);
      onUpload({ ...newDoc, status: "error" });
      alert(error instanceof Error ? error.message : "An error occurred during upload.");
    }
  };

  const onDrop = useCallback(
    async (acceptedFiles: File[]) => {
      setUploading(true);
      await Promise.all(acceptedFiles.map(uploadFile));
      setUploading(false);
    },
    // eslint-disable-next-line react-hooks/exhaustive-deps
    []
  );

  const { getRootProps, getInputProps, isDragActive } = useDropzone({
    onDrop,
    accept: ACCEPTED_TYPES,
    multiple: true,
    maxSize: 50 * 1024 * 1024,
  });

  return (
    <div className="flex flex-col gap-3 h-full">
      {/* Dropzone */}
      <div
        {...getRootProps()}
        id="document-dropzone"
        className={`dropzone-inner relative overflow-hidden border-2 border-dashed rounded-3xl px-6 py-10 text-center cursor-pointer transition-all duration-200 ${
          isDragActive
            ? "border-[#8b5cf6] bg-[rgba(139,92,246,0.05)] shadow-[0_0_40px_rgba(139,92,246,0.2)] drag-active"
            : "border-white/[0.08] bg-[linear-gradient(135deg,rgba(139,92,246,0.08)_0%,rgba(59,130,246,0.04)_100%)] hover:border-[#8b5cf6] hover:shadow-[0_0_40px_rgba(139,92,246,0.2)]"
        }`}
      >
        <input {...getInputProps()} id="document-file-input" />
        <div className="relative z-10 flex flex-col items-center gap-3">
          <div className="w-12 h-12 rounded-xl bg-[rgba(139,92,246,0.15)] border border-[rgba(139,92,246,0.3)] flex items-center justify-center text-[#8b5cf6]">
            {uploading ? (
              <Loader2 size={22} style={{ animation: "spin 0.7s linear infinite" }} />
            ) : (
              <Upload size={22} />
            )}
          </div>

          <div>
            <p className="font-semibold text-[0.9375rem] text-[#f1f0ff] mb-1">
              {isDragActive ? "Drop files here" : "Upload Documents"}
            </p>
            <p className="text-[0.8125rem] text-[#6b6b85]">Drag &amp; drop or click to browse</p>
          </div>

          <div className="flex gap-2 flex-wrap justify-center">
            {["PDF", "DOCX", "TXT", "MD"].map((ext) => (
              <span
                key={ext}
                className="inline-flex items-center gap-1 px-2 py-0.5 rounded-full text-[0.7rem] font-medium bg-[#1c1c28] text-[#6b6b85] border border-white/[0.08]"
              >
                .{ext.toLowerCase()}
              </span>
            ))}
          </div>
        </div>
      </div>

      {/* Document list */}
      {documents.length > 0 && (
        <div>
          <p className="text-[0.6875rem] font-semibold tracking-widest uppercase text-[#6b6b85] mb-2">
            Uploaded ({documents.length})
          </p>
          <div className="flex flex-col gap-2">
            {documents.map((doc) => (
              <div
                key={doc.id}
                id={`doc-item-${doc.id}`}
                className="flex items-center gap-3 p-3 rounded-xl border border-white/[0.08] bg-[#16161f] transition-all duration-150 hover:bg-[#222230] hover:border-[rgba(139,92,246,0.25)]"
              >
                <DocIcon name={doc.name} />
                <div className="flex-1 overflow-hidden">
                  <p className="truncate font-medium text-[0.8125rem] text-[#f1f0ff]">{doc.name}</p>
                  <p className="text-xs text-[#6b6b85]">{formatBytes(doc.size)}</p>
                </div>
                <div className="flex items-center gap-1">
                  {doc.status === "uploading" && (
                    <Loader2 size={14} className="text-[#8b5cf6]" style={{ animation: "spin 0.7s linear infinite" }} />
                  )}
                  {doc.status === "ready" && <CheckCircle size={14} className="text-[#10b981]" />}
                  {doc.status === "error" && <AlertCircle size={14} className="text-[#ef4444]" />}
                  <button
                    id={`doc-remove-${doc.id}`}
                    onClick={() => onRemove(doc.id)}
                    title="Remove"
                    className="p-1 rounded-lg text-[#6b6b85] hover:bg-[#222230] hover:text-[#f1f0ff] transition-colors duration-150 cursor-pointer"
                  >
                    <X size={13} />
                  </button>
                </div>
              </div>
            ))}
          </div>
        </div>
      )}

      {/* Empty state */}
      {documents.length === 0 && (
        <div className="flex flex-col items-center justify-center gap-4 py-6 px-6 text-center text-[#6b6b85]">
          <div className="w-14 h-14 rounded-2xl bg-[#1c1c28] border border-white/[0.08] flex items-center justify-center">
            <FileText size={22} className="text-[#6b6b85]" />
          </div>
          <div>
            <p className="text-sm font-medium text-[#a1a1bc]">No documents yet</p>
            <p className="text-[0.8125rem] text-[#6b6b85]">Upload files to enable document search</p>
          </div>
        </div>
      )}

      {/* Info note */}
      <div className="mt-auto bg-[#16161f] border border-white/[0.08] rounded-2xl p-3">
        <p className="text-xs text-[#6b6b85] leading-relaxed">
          <File size={11} className="inline align-middle mr-1" />
          Documents are chunked, embedded, and stored in ChromaDB for hybrid search retrieval.
        </p>
      </div>
    </div>
  );
}
