"use client";

import { CheckCircle, Clock, Loader2, AlertTriangle, Search, Brain, Shield, Zap } from "lucide-react";
import type { AgentStep } from "../page";

interface Props {
  steps: AgentStep[];
}

const NODE_CONFIG: Record<AgentStep["node"], { icon: React.ReactNode; label: string; color: string; colorRaw: string }> = {
  planner:     { icon: <Brain size={14} />,  label: "Planner",     color: "text-[#8b5cf6]", colorRaw: "#8b5cf6" },
  retriever:   { icon: <Search size={14} />, label: "Retriever",   color: "text-[#3b82f6]", colorRaw: "#3b82f6" },
  synthesizer: { icon: <Zap size={14} />,    label: "Synthesizer", color: "text-[#06b6d4]", colorRaw: "#06b6d4" },
  critic:      { icon: <Shield size={14} />, label: "Critic",      color: "text-[#10b981]", colorRaw: "#10b981" },
};

function StepStatusIcon({ status }: { status: AgentStep["status"] }) {
  if (status === "active") {
    return <Loader2 size={13} className="text-[#8b5cf6]" style={{ animation: "spin 0.7s linear infinite" }} />;
  }
  if (status === "done") return <CheckCircle size={13} className="text-[#10b981]" />;
  if (status === "error") return <AlertTriangle size={13} className="text-[#ef4444]" />;
  return <Clock size={13} className="text-[#6b6b85]" />;
}

export default function AgentStepsTrace({ steps }: Props) {
  if (steps.length === 0) {
    return (
      <div className="flex flex-col items-center justify-center gap-4 py-12 px-6 text-center text-[#6b6b85]">
        <div className="w-14 h-14 rounded-2xl bg-[#1c1c28] border border-white/[0.08] flex items-center justify-center text-2xl">
          <Brain size={22} className="text-[#6b6b85]" />
        </div>
        <div>
          <p className="text-sm font-medium text-[#a1a1bc]">No trace yet</p>
          <p className="text-[0.8125rem] text-[#6b6b85]">Ask a question to see the agent reasoning steps here</p>
        </div>
      </div>
    );
  }

  return (
    <div className="flex flex-col gap-2">
      <p className="text-[0.6875rem] font-semibold tracking-widest uppercase text-[#6b6b85] mb-1">
        Agent Execution Trace
      </p>

      {steps.map((step, index) => {
        const config = NODE_CONFIG[step.node];
        const isActive = step.status === "active";
        const isDone = step.status === "done";
        const isError = step.status === "error";

        return (
          <div
            key={step.id}
            id={`step-${step.id}`}
            className={`rounded-2xl p-3.5 border transition-all duration-300 ${
              isActive
                ? "bg-[rgba(139,92,246,0.06)] border-[rgba(139,92,246,0.4)] animate-pulse-icon"
                : isDone
                ? "bg-[rgba(16,185,129,0.04)] border-[rgba(16,185,129,0.2)]"
                : isError
                ? "bg-[#16161f] border-[rgba(239,68,68,0.3)]"
                : "bg-[#16161f] border-white/[0.08]"
            }`}
          >
            {/* Step header */}
            <div className="flex items-center gap-2 mb-2">
              {/* Index bubble */}
              <div
                className={`w-5 h-5 rounded-full flex items-center justify-center text-[0.65rem] font-bold flex-shrink-0 border ${
                  isDone
                    ? "bg-[rgba(16,185,129,0.2)] border-[rgba(16,185,129,0.4)] text-[#10b981]"
                    : isActive
                    ? "bg-[rgba(139,92,246,0.2)] border-[rgba(139,92,246,0.4)] text-[#8b5cf6]"
                    : "bg-[#1c1c28] border-white/[0.08] text-[#6b6b85]"
                }`}
              >
                {index + 1}
              </div>

              {/* Node tag */}
              <span
                className="inline-flex items-center gap-1.5 px-2 py-0.5 rounded-full text-[0.75rem] font-medium border"
                style={{
                  background: `${config.colorRaw}18`,
                  color: config.colorRaw,
                  borderColor: `${config.colorRaw}33`,
                }}
              >
                {config.icon}
                {config.label}
              </span>

              {/* Status icon */}
              <div className="ml-auto">
                <StepStatusIcon status={step.status} />
              </div>
            </div>

            {/* Step label */}
            <p
              className={`text-[0.8125rem] font-medium ${
                isActive ? "text-[#f1f0ff]" : "text-[#a1a1bc]"
              } ${step.detail ? "mb-1" : ""}`}
            >
              {step.label}
            </p>

            {/* Detail */}
            {step.detail && (
              <p className="text-xs text-[#6b6b85] leading-relaxed font-mono bg-[#0a0a0f] px-2.5 py-1.5 rounded-lg mt-1 truncate">
                {step.detail}
              </p>
            )}

            {/* Active progress bar */}
            {isActive && (
              <div className="h-[3px] bg-[#1c1c28] rounded-full overflow-hidden mt-2 progress-bar-indeterminate">
                <div
                  className="h-full rounded-full progress-bar-fill"
                  style={{ background: "linear-gradient(135deg, #8b5cf6 0%, #3b82f6 100%)" }}
                />
              </div>
            )}
          </div>
        );
      })}
    </div>
  );
}
