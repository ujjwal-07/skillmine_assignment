"use client";

import { useState, useEffect } from "react";
import DocumentUpload from "./components/DocumentUpload";
import ChatInterface from "./components/ChatInterface";
import AgentStepsTrace from "./components/AgentStepsTrace";
import { FileText, Brain, Zap, Github } from "lucide-react";

export interface UploadedDocument {
  id: string;
  name: string;
  type: string;
  size: number;
  uploadedAt: Date;
  status: "uploading" | "ready" | "error";
}

export interface AgentStep {
  id: string;
  node: "planner" | "retriever" | "synthesizer" | "critic";
  label: string;
  status: "pending" | "active" | "done" | "error";
  detail?: string;
  timestamp?: Date;
}

export interface Message {
  id: string;
  role: "user" | "assistant";
  content: string;
  citations?: Citation[];
  agentSteps?: AgentStep[];
  timestamp: Date;
  isStreaming?: boolean;
}

export interface Citation {
  id: number;
  sourceType: "document" | "web";
  title: string;
  snippet: string;
  url?: string;
  filename?: string;
  page?: number;
}

export default function HomePage() {
  const [documents, setDocuments] = useState<UploadedDocument[]>([]);
  const [messages, setMessages] = useState<Message[]>([]);
  const [activeSteps, setActiveSteps] = useState<AgentStep[]>([]);
  const [sidebarTab, setSidebarTab] = useState<"docs" | "trace">("docs");
  const [isLoaded, setIsLoaded] = useState(false);

  // Load from localStorage on mount
  useEffect(() => {
    const savedDocs = localStorage.getItem("researchmind_docs");
    if (savedDocs) {
      try {
        const parsedDocs = JSON.parse(savedDocs, (key, value) => {
          if (key === "uploadedAt" || key === "timestamp") return new Date(value);
          return value;
        });
        setDocuments(parsedDocs);
      } catch (e) {
        console.error("Failed to parse saved documents", e);
      }
    }

    const savedMessages = localStorage.getItem("researchmind_messages");
    if (savedMessages) {
      try {
        const parsedMessages = JSON.parse(savedMessages, (key, value) => {
          if (key === "uploadedAt" || key === "timestamp") return new Date(value);
          return value;
        });
        setMessages(parsedMessages);
      } catch (e) {
        console.error("Failed to parse saved messages", e);
      }
    }
    
    setIsLoaded(true);
  }, []);

  // Save documents to localStorage whenever they change
  useEffect(() => {
    if (isLoaded) {
      localStorage.setItem("researchmind_docs", JSON.stringify(documents));
    }
  }, [documents, isLoaded]);

  // Save messages to localStorage whenever they change
  useEffect(() => {
    if (isLoaded) {
      localStorage.setItem("researchmind_messages", JSON.stringify(messages));
    }
  }, [messages, isLoaded]);

  const handleDocumentUpload = (newDoc: UploadedDocument, oldId?: string) => {
    setDocuments((prev) => {
      const existing = prev.findIndex((d) => d.id === (oldId || newDoc.id));
      if (existing >= 0) {
        const updated = [...prev];
        updated[existing] = newDoc;
        return updated;
      }
      return [...prev, newDoc];
    });
  };

  const handleDocumentRemove = (id: string) => {
    setDocuments((prev) => prev.filter((d) => d.id !== id));
  };

  const handleNewMessage = (message: Message) => {
    setMessages((prev) => [...prev, message]);
  };

  const handleStepsUpdate = (steps: AgentStep[]) => {
    setActiveSteps(steps);
    setSidebarTab("trace");
  };

  return (
    <div className="grid grid-cols-[320px_1fr] grid-rows-[auto_1fr] min-h-screen max-h-screen overflow-hidden">
      {/* ── HEADER ── */}
      <header className="col-span-2 flex items-center justify-between px-6 h-[60px] bg-[rgba(10,10,15,0.9)] backdrop-blur-xl border-b border-white/[0.08] sticky top-0 z-50">
        <div className="flex items-center gap-3">
          <div className="w-8 h-8 rounded-xl bg-gradient-brand flex items-center justify-center shadow-[0_0_40px_rgba(139,92,246,0.2)]">
            <Brain size={18} color="white" />
          </div>
          <div>
            <h1 className="text-base font-bold tracking-tight leading-none">
              <span className="gradient-text">ResearchMind</span>
            </h1>
            <p className="text-[0.7rem] text-[#6b6b85] mt-0.5">
              AI-Powered Multi-Source Research Assistant
            </p>
          </div>
        </div>

        <div className="flex items-center gap-2">
          <div className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-full text-xs font-medium bg-[rgba(16,185,129,0.15)] text-[#34d399] border border-[rgba(16,185,129,0.25)]">
            <span className="w-1.5 h-1.5 rounded-full bg-[#10b981] inline-block" />
            Backend Live
          </div>
          <a
            href="https://github.com"
            target="_blank"
            rel="noopener noreferrer"
            className="p-2 rounded-lg text-[#a1a1bc] hover:bg-[#222230] hover:text-[#f1f0ff] transition-colors duration-150"
            title="GitHub"
          >
            <Github size={16} />
          </a>
        </div>
      </header>

      {/* ── SIDEBAR ── */}
      <aside className="border-r border-white/[0.08] bg-[#111118] overflow-y-auto flex flex-col gap-4 p-5">
        {/* Tab switcher */}
        <div className="flex bg-[#16161f] rounded-xl p-1 gap-1">
          <button
            id="sidebar-tab-docs"
            onClick={() => setSidebarTab("docs")}
            className={`flex-1 flex items-center justify-center gap-1.5 py-1.5 px-3 rounded-lg text-[0.8125rem] font-medium transition-all duration-150 cursor-pointer ${
              sidebarTab === "docs"
                ? "bg-gradient-brand text-white shadow-[0_4px_15px_rgba(139,92,246,0.3)]"
                : "text-[#6b6b85] hover:text-[#a1a1bc]"
            }`}
          >
            <FileText size={13} />
            Documents
          </button>
          <button
            id="sidebar-tab-trace"
            onClick={() => setSidebarTab("trace")}
            className={`flex-1 flex items-center justify-center gap-1.5 py-1.5 px-3 rounded-lg text-[0.8125rem] font-medium transition-all duration-150 cursor-pointer ${
              sidebarTab === "trace"
                ? "bg-gradient-brand text-white shadow-[0_4px_15px_rgba(139,92,246,0.3)]"
                : "text-[#6b6b85] hover:text-[#a1a1bc]"
            }`}
          >
            <Zap size={13} />
            Agent Trace
          </button>
        </div>

        {sidebarTab === "docs" ? (
          <DocumentUpload
            documents={documents}
            onUpload={handleDocumentUpload}
            onRemove={handleDocumentRemove}
          />
        ) : (
          <AgentStepsTrace steps={activeSteps} />
        )}
      </aside>

      {/* ── MAIN CHAT AREA ── */}
      <main className="overflow-y-auto flex flex-col bg-[#0a0a0f]">
        <ChatInterface
          messages={messages}
          documents={documents}
          onNewMessage={handleNewMessage}
          onStepsUpdate={handleStepsUpdate}
          setMessages={setMessages}
        />
      </main>
    </div>
  );
}
