import type { Metadata } from "next";
import { Inter } from "next/font/google";
import "./globals.css";

const inter = Inter({ subsets: ["latin"] });

export const metadata: Metadata = {
  title: "ResearchMind — AI-Powered Research Assistant",
  description:
    "Upload documents, ask complex multi-source research questions, and get grounded, cited answers powered by an agentic AI pipeline.",
  keywords: ["AI", "RAG", "research assistant", "document analysis", "LangGraph"],
  openGraph: {
    title: "ResearchMind — AI-Powered Research Assistant",
    description: "Multi-source AI research assistant with LangGraph agents",
    type: "website",
  },
};

export default function RootLayout({
  children,
}: Readonly<{ children: React.ReactNode }>) {
  return (
    <html lang="en" className="dark">
      <body className={`${inter.className} antialiased bg-[#0a0a0f] text-[#f1f0ff] min-h-screen overflow-x-hidden`}>
        {children}
      </body>
    </html>
  );
}
