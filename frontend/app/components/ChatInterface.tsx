"use client";

import { useState, useRef, useEffect, useCallback } from "react";
import {
  Send,
  Bot,
  User,
  Globe,
  BookOpen,
  Sparkles,
  RotateCcw,
  Square,
} from "lucide-react";
import type { Message, UploadedDocument, AgentStep, Citation } from "../page";
import { CitationBadge } from "./CitationBadge";

interface Props {
  messages: Message[];
  documents: UploadedDocument[];
  onNewMessage: (msg: Message) => void;
  onStepsUpdate: (steps: AgentStep[]) => void;
  setMessages: React.Dispatch<React.SetStateAction<Message[]>>;
}

const EXAMPLE_QUESTIONS = [
  "Summarize the key findings across all uploaded documents",
  "What are the main differences between the policies described?",
  "Find the latest research on transformer architectures",
  "Compare the methodologies used in the uploaded papers",
];

function renderContent(content: string, citations?: Citation[]) {
  if (!citations || citations.length === 0) {
    return <span>{content}</span>;
  }
  const parts = content.split(/(\[\d+\])/g);
  return (
    <>
      {parts.map((part, i) => {
        const match = part.match(/^\[(\d+)\]$/);
        if (match) {
          const citeId = parseInt(match[1]);
          const citation = citations.find((c) => c.id === citeId);
          if (citation) {
            return <CitationBadge key={i} citation={citation} index={citeId - 1} />;
          }
        }
        return <span key={i}>{part}</span>;
      })}
    </>
  );
}

export default function ChatInterface({
  messages,
  documents,
  onNewMessage,
  onStepsUpdate,
  setMessages,
}: Props) {
  const [query, setQuery] = useState("");
  const [isLoading, setIsLoading] = useState(false);
  const [useWebSearch, setUseWebSearch] = useState(true);
  const messagesEndRef = useRef<HTMLDivElement>(null);
  const textareaRef = useRef<HTMLTextAreaElement>(null);
  const abortControllerRef = useRef<AbortController | null>(null);

  useEffect(() => {
    messagesEndRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages]);

  const handleSubmit = useCallback(async () => {
    const trimmed = query.trim();
    if (!trimmed || isLoading) return;

    setQuery("");
    setIsLoading(true);

    const userMsg: Message = {
      id: `user-${Date.now()}`,
      role: "user",
      content: trimmed,
      timestamp: new Date(),
    };
    onNewMessage(userMsg);

    const assistantId = `assistant-${Date.now()}`;
    const placeholderMsg: Message = {
      id: assistantId,
      role: "assistant",
      content: "",
      timestamp: new Date(),
      isStreaming: true,
      agentSteps: [],
    };
    onNewMessage(placeholderMsg);

    const initialSteps: AgentStep[] = [
      { id: "s1", node: "planner", label: "Decomposing query into sub-questions...", status: "active" },
      { id: "s2", node: "retriever", label: "Searching documents and web...", status: "pending" },
      { id: "s3", node: "synthesizer", label: "Generating grounded answer...", status: "pending" },
      { id: "s4", node: "critic", label: "Verifying citations and faithfulness...", status: "pending" },
    ];
    onStepsUpdate(initialSteps);

    abortControllerRef.current = new AbortController();

    try {
      const backendUrl = process.env.NEXT_PUBLIC_BACKEND_URL || "http://localhost:8000";
      const response = await fetch(`${backendUrl}/chat/stream`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        signal: abortControllerRef.current.signal,
        body: JSON.stringify({
          query: trimmed,
          use_web_search: useWebSearch,
          document_ids: documents.filter((d) => d.status === "ready").map((d) => d.id),
          chat_history: messages.map(m => ({ role: m.role, content: m.content })),
        }),
      });

      if (!response.ok || !response.body) {
        throw new Error(`Request failed: ${response.statusText}`);
      }

      const reader = response.body.getReader();
      const decoder = new TextDecoder();
      let accumulated = "";
      let currentSteps = [...initialSteps];
      let buffer = "";

      while (true) {
        const { value, done } = await reader.read();
        if (done) break;

        buffer += decoder.decode(value, { stream: true });
        const lines = buffer.split("\n");
        buffer = lines.pop() || ""; // Keep the incomplete line in the buffer

        for (const line of lines) {
          if (line.startsWith("data: ")) {
            const jsonStr = line.slice(6).trim();
            if (!jsonStr || jsonStr === "[DONE]") continue;
            try {
              const event = JSON.parse(jsonStr);
              if (event.type === "step_update") {
                currentSteps = currentSteps.map((s) =>
                  s.node === event.node
                    ? { ...s, status: event.status, label: event.label || s.label, detail: event.detail }
                    : s
                );
                onStepsUpdate(currentSteps);
                const stepOrder = ["planner", "retriever", "synthesizer", "critic"];
                const nextIdx = stepOrder.indexOf(event.node) + 1;
                if (event.status === "done" && nextIdx < stepOrder.length) {
                  currentSteps = currentSteps.map((s) =>
                    s.node === stepOrder[nextIdx] ? { ...s, status: "active" } : s
                  );
                  onStepsUpdate([...currentSteps]);
                }
              } else if (event.type === "token") {
                accumulated += event.content;
                setMessages((prev) =>
                  prev.map((m) =>
                    m.id === assistantId ? { ...m, content: accumulated, isStreaming: true } : m
                  )
                );
              } else if (event.type === "done") {
                currentSteps = currentSteps.map((s) => ({ ...s, status: "done" as const }));
                onStepsUpdate(currentSteps);
                setMessages((prev) =>
                  prev.map((m) =>
                    m.id === assistantId
                      ? { ...m, content: event.answer || accumulated, citations: event.citations || [], isStreaming: false, agentSteps: currentSteps }
                      : m
                  )
                );
              }
            } catch {
              // Skip invalid JSON
            }
          }
        }
      }
    } catch (err: any) {
      if (err.name === "AbortError") {
        setMessages((prev) =>
          prev.map((m) =>
            m.id === assistantId
              ? {
                  ...m,
                  content: m.content ? m.content + "\n\n[Generation stopped by user]" : "[Generation stopped by user]",
                  isStreaming: false,
                }
              : m
          )
        );
      } else {
        setMessages((prev) =>
          prev.map((m) =>
            m.id === assistantId
              ? {
                  ...m,
                  content: `⚠️ Error: ${err instanceof Error ? err.message : "Could not reach the backend."}`,
                  isStreaming: false,
                }
              : m
          )
        );
        onStepsUpdate(
          ["planner", "retriever", "synthesizer", "critic"].map((node, i) => ({
            id: `s${i + 1}`,
            node: node as AgentStep["node"],
            label: "Failed",
            status: "error" as const,
          }))
        );
      }
    } finally {
      setIsLoading(false);
      abortControllerRef.current = null;
    }
  }, [query, isLoading, useWebSearch, documents, messages, onNewMessage, onStepsUpdate, setMessages]);

  const handleKeyDown = (e: React.KeyboardEvent<HTMLTextAreaElement>) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      handleSubmit();
    }
  };

  const handleClear = () => {
    setMessages([]);
    onStepsUpdate([]);
  };

  return (
    <div className="flex flex-col h-full">
      {/* Messages */}
      <div className="flex-1 overflow-y-auto py-4">
        {messages.length === 0 ? (
          /* Welcome / empty state */
          <div className="flex flex-col items-center justify-center h-full px-8 gap-8">
            <div className="text-center">
              <div className="w-16 h-16 rounded-2xl bg-gradient-brand flex items-center justify-center mx-auto mb-4 shadow-[0_0_40px_rgba(139,92,246,0.2)]">
                <Sparkles size={28} color="white" />
              </div>
              <h2 className="text-xl font-semibold text-[#f1f0ff] mb-2 tracking-tight">
                What would you like to research?
              </h2>
              <p className="text-[#6b6b85] text-sm max-w-[440px] leading-relaxed">
                Ask complex, multi-source questions. The AI agent will decompose your
                query, search your documents and the web, then synthesize a cited answer.
              </p>
            </div>

            {/* Example questions */}
            <div className="w-full max-w-xl">
              <p className="text-[0.6875rem] font-semibold tracking-widest uppercase text-[#6b6b85] text-center mb-3">
                Try asking
              </p>
              <div className="grid grid-cols-2 gap-3">
                {EXAMPLE_QUESTIONS.map((q) => (
                  <button
                    key={q}
                    id={`example-q-${q.slice(0, 20).replace(/\s/g, "-")}`}
                    onClick={() => setQuery(q)}
                    className="text-left p-3.5 text-[0.8125rem] text-[#a1a1bc] bg-[#16161f] border border-white/[0.08] rounded-2xl leading-relaxed font-normal hover:border-[rgba(139,92,246,0.2)] hover:shadow-[0_4px_24px_rgba(0,0,0,0.4)] transition-all duration-200 cursor-pointer"
                  >
                    {q}
                  </button>
                ))}
              </div>
            </div>
          </div>
        ) : (
          <>
            {messages.map((msg) => (
              <div
                key={msg.id}
                id={`message-${msg.id}`}
                className={`flex gap-4 px-6 py-5 animate-fade-slide ${
                  msg.role === "assistant"
                    ? "bg-[rgba(139,92,246,0.04)] border-l-[3px] border-[rgba(139,92,246,0.3)]"
                    : "bg-transparent"
                }`}
              >
                {/* Avatar */}
                <div
                  className={`w-9 h-9 rounded-full flex items-center justify-center flex-shrink-0 text-sm font-semibold ${
                    msg.role === "user"
                      ? "bg-gradient-brand text-white"
                      : "bg-[rgba(139,92,246,0.2)] border border-[rgba(139,92,246,0.3)] text-[#8b5cf6]"
                  }`}
                >
                  {msg.role === "user" ? <User size={16} /> : <Bot size={16} />}
                </div>

                {/* Content */}
                <div className="flex-1 min-w-0">
                  <p className="text-[0.8rem] text-[#6b6b85] mb-1.5 font-medium">
                    {msg.role === "user" ? "You" : "ResearchMind"}
                    <span className="ml-2 font-normal">
                      {msg.timestamp.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" })}
                    </span>
                  </p>

                  <div
                    className={`text-[0.9375rem] leading-7 text-[#f1f0ff] ${msg.isStreaming ? "streaming-cursor" : ""}`}
                  >
                    {renderContent(msg.content, msg.citations)}
                  </div>

                  {/* Citations list */}
                  {msg.citations && msg.citations.length > 0 && !msg.isStreaming && (
                    <div className="mt-4">
                      <p className="text-[0.6875rem] font-semibold tracking-widest uppercase text-[#6b6b85] mb-2">
                        Sources ({msg.citations.length})
                      </p>
                      <div className="flex flex-col gap-2">
                        {msg.citations.map((c, idx) => (
                          <div
                            key={c.id}
                            id={`citation-source-${c.id}`}
                            className="bg-[#16161f] border border-white/[0.08] rounded-2xl p-3 text-[0.8125rem] hover:border-[rgba(139,92,246,0.2)] transition-colors duration-200"
                          >
                            <div className="flex items-center gap-2 mb-1">
                              <span className="inline-flex items-center justify-center px-2 py-0.5 rounded-full text-[0.65rem] font-semibold bg-[#1c1c28] border border-white/[0.08] text-[#6b6b85]">
                                {idx + 1}
                              </span>
                              {c.sourceType === "web" ? (
                                <Globe size={13} className="text-[#3b82f6]" />
                              ) : (
                                <BookOpen size={13} className="text-[#8b5cf6]" />
                              )}
                              <span className="font-semibold text-[#f1f0ff]">{c.title}</span>
                              {c.filename && (
                                <span className="text-[#6b6b85] text-xs">
                                  {c.filename}{c.page ? ` · p.${c.page}` : ""}
                                </span>
                              )}
                              {c.url && (
                                <a
                                  href={c.url}
                                  target="_blank"
                                  rel="noopener noreferrer"
                                  className="text-xs text-[#3b82f6] no-underline ml-auto hover:underline"
                                >
                                  Visit →
                                </a>
                              )}
                            </div>
                            <p className="text-[#6b6b85] italic leading-relaxed">
                              &ldquo;{c.snippet}&rdquo;
                            </p>
                          </div>
                        ))}
                      </div>
                    </div>
                  )}
                </div>
              </div>
            ))}
            <div ref={messagesEndRef} />
          </>
        )}
      </div>

      {/* Input area */}
      <div className="border-t border-white/[0.08] px-6 py-4 bg-[#111118]">
        {/* Toggles */}
        <div className="flex items-center gap-3 mb-3">
          <button
            id="toggle-web-search"
            onClick={() => setUseWebSearch((prev) => !prev)}
            className={`inline-flex items-center gap-1.5 px-2.5 py-1 rounded-full text-xs font-medium cursor-pointer transition-all duration-150 ${
              useWebSearch
                ? "bg-[rgba(59,130,246,0.15)] text-[#60a5fa] border border-[rgba(59,130,246,0.25)]"
                : "bg-[#1c1c28] text-[#6b6b85] border border-white/[0.08]"
            }`}
          >
            <Globe size={11} />
            Web search {useWebSearch ? "ON" : "OFF"}
          </button>

          {documents.filter((d) => d.status === "ready").length > 0 && (
            <span className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-full text-xs font-medium bg-[rgba(139,92,246,0.15)] text-[#a78bfa] border border-[rgba(139,92,246,0.25)]">
              <BookOpen size={11} />
              {documents.filter((d) => d.status === "ready").length} doc(s) loaded
            </span>
          )}

          {messages.length > 0 && (
            <button
              id="clear-chat"
              onClick={handleClear}
              className="ml-auto inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium text-[#a1a1bc] rounded-lg hover:bg-[#222230] hover:text-[#f1f0ff] transition-all duration-150 cursor-pointer"
            >
              <RotateCcw size={13} />
              Clear chat
            </button>
          )}
        </div>

        {/* Textarea + Send */}
        <div className="flex gap-3 items-end">
          <textarea
            ref={textareaRef}
            id="chat-input"
            className="flex-1 resize-none bg-[#1c1c28] border border-white/[0.08] rounded-xl px-4 py-3 text-[0.9375rem] text-[#f1f0ff] placeholder-[#6b6b85] outline-none focus:border-[#8b5cf6] focus:ring-2 focus:ring-[rgba(139,92,246,0.15)] transition-all duration-150 font-[inherit] leading-relaxed disabled:opacity-50"
            placeholder="Ask a complex research question… (Shift+Enter for new line)"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            onKeyDown={handleKeyDown}
            rows={2}
            disabled={isLoading}
          />
          {isLoading ? (
            <button
              id="stop-button"
              onClick={() => abortControllerRef.current?.abort()}
              className="h-14 px-5 rounded-xl bg-[rgba(239,68,68,0.2)] text-[#ef4444] border border-[#ef4444] font-medium flex items-center justify-center hover:bg-[#ef4444] hover:text-white transition-all duration-150 cursor-pointer"
            >
              <Square size={18} fill="currentColor" />
            </button>
          ) : (
            <button
              id="send-button"
              onClick={handleSubmit}
              disabled={!query.trim()}
              className="h-14 px-5 rounded-xl bg-gradient-brand text-white font-medium flex items-center justify-center shadow-[0_4px_15px_rgba(139,92,246,0.3)] hover:opacity-90 hover:shadow-[0_6px_25px_rgba(139,92,246,0.45)] hover:-translate-y-px transition-all duration-150 disabled:opacity-50 disabled:cursor-not-allowed disabled:transform-none cursor-pointer"
            >
              <Send size={18} />
            </button>
          )}
        </div>
      </div>
    </div>
  );
}
