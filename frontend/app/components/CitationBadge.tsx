"use client";

import { useState } from "react";
import type { Citation } from "../page";

interface Props {
  citation: Citation;
  index: number;
}

const CITATION_COLORS = [
  { bg: "rgba(139,92,246,0.2)", color: "#a78bfa", border: "rgba(139,92,246,0.4)" },
  { bg: "rgba(59,130,246,0.2)",  color: "#60a5fa", border: "rgba(59,130,246,0.4)" },
  { bg: "rgba(16,185,129,0.2)",  color: "#34d399", border: "rgba(16,185,129,0.4)" },
  { bg: "rgba(245,158,11,0.2)",  color: "#fbbf24", border: "rgba(245,158,11,0.4)" },
  { bg: "rgba(236,72,153,0.2)",  color: "#f472b6", border: "rgba(236,72,153,0.4)" },
];

export function CitationBadge({ citation, index }: Props) {
  const [open, setOpen] = useState(false);
  const colors = CITATION_COLORS[index % CITATION_COLORS.length];

  return (
    <span className="relative inline">
      <button
        id={`citation-badge-${citation.id}`}
        onClick={() => setOpen((prev) => !prev)}
        title={`Source: ${citation.title}`}
        className="inline-flex items-center justify-center w-[18px] h-[18px] rounded-full text-[0.65rem] font-bold cursor-pointer transition-transform duration-150 hover:scale-115 align-super mx-0.5 border"
        style={{
          background: colors.bg,
          color: colors.color,
          borderColor: colors.border,
        }}
      >
        {citation.id}
      </button>

      {open && (
        <span
          className="absolute bottom-[130%] left-0 z-[200] block min-w-[280px] max-w-[360px] bg-[#1c1c28] border border-[rgba(139,92,246,0.4)] rounded-2xl p-4 text-sm animate-fade-slide shadow-[0_4px_24px_rgba(0,0,0,0.4)]"
        >
          {/* Header */}
          <span className="flex items-center gap-1.5 mb-2">
            <span
              className="text-[0.7rem] font-semibold px-2 py-0.5 rounded-full"
              style={{
                background: citation.sourceType === "document" ? "rgba(139,92,246,0.15)" : "rgba(59,130,246,0.15)",
                color: citation.sourceType === "document" ? "#8b5cf6" : "#3b82f6",
              }}
            >
              {citation.sourceType === "document" ? "📄 Document" : "🌐 Web"}
            </span>
            <span className="font-semibold text-[0.8rem] text-[#f1f0ff]">{citation.title}</span>
          </span>

          {/* Snippet */}
          <span className="block text-[0.8125rem] text-[#a1a1bc] leading-relaxed italic px-2 py-2 bg-[#0a0a0f] rounded-lg mb-2">
            &ldquo;{citation.snippet}&rdquo;
          </span>

          {/* Footer */}
          <span className="flex items-center gap-2">
            {citation.filename && (
              <span className="text-xs text-[#6b6b85]">
                {citation.filename}{citation.page ? ` · Page ${citation.page}` : ""}
              </span>
            )}
            {citation.url && (
              <a
                href={citation.url}
                target="_blank"
                rel="noopener noreferrer"
                className="text-xs text-[#3b82f6] no-underline hover:underline"
              >
                Visit →
              </a>
            )}
            <button
              onClick={() => setOpen(false)}
              className="ml-auto text-xs text-[#6b6b85] cursor-pointer hover:text-[#a1a1bc] transition-colors"
            >
              Close
            </button>
          </span>
        </span>
      )}
    </span>
  );
}
