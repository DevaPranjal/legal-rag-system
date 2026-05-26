"use client";

import React, { useState, useEffect, useRef } from "react";
import {
  Scale,
  MessageSquare,
  Settings,
  ChevronLeft,
  ChevronRight,
  Send,
  RefreshCw,
  Sliders,
  Database,
  Sparkles,
  Plus,
  Trash2,
  ThumbsUp,
  ThumbsDown,
  Check,
  ExternalLink,
  AlertTriangle,
  FileText,
  Layers,
  Search,
  BookOpen,
  Info,
  Globe,
  Cpu,
  X
} from "lucide-react";

// Types
interface Source {
  title: string;
  document_id: string;
  court: string;
  section?: string;
  score: number;
  source_url?: string;
}

interface Message {
  id: string;
  role: "user" | "assistant";
  content: string;
  sources?: Source[];
  reasoning_steps?: string[];
  is_in_scope?: boolean;
  trace_id?: string;
  feedbackSubmitted?: boolean;
  feedbackScore?: number;
  loading?: boolean;
}

interface ChatSession {
  id: string;
  title: string;
  messages: Message[];
  ragMode: "Standard" | "Agentic";
  model: string;
  topK: number;
  useHybrid: boolean;
  createdAt: number;
}

// Markdown parser helper for rich rendering
function LegalMarkdown({ text }: { text: string }) {
  if (!text) return null;

  // Split content by double newlines for paragraphs
  const paragraphs = text.split("\n\n");

  return (
    <div className="prose-legal space-y-3">
      {paragraphs.map((para, pIdx) => {
        const trimmed = para.trim();
        if (!trimmed) return null;

        // Check if paragraph is an unordered list
        if (trimmed.startsWith("* ") || trimmed.startsWith("- ")) {
          const items = trimmed.split(/\n[\*\-]\s/);
          return (
            <ul key={pIdx} className="list-disc pl-5 space-y-1 my-2">
              {items.map((item, iIdx) => {
                const cleanedItem = item.replace(/^[\*\-]\s/, "").trim();
                return <li key={iIdx}>{parseInlineStyles(cleanedItem)}</li>;
              })}
            </ul>
          );
        }

        // Check if paragraph is an ordered list
        if (/^\d+\.\s/.test(trimmed)) {
          const items = trimmed.split(/\n\d+\.\s/);
          return (
            <ol key={pIdx} className="list-decimal pl-5 space-y-1 my-2">
              {items.map((item, iIdx) => {
                const cleanedItem = item.replace(/^\d+\.\s/, "").trim();
                return <li key={iIdx}>{parseInlineStyles(cleanedItem)}</li>;
              })}
            </ol>
          );
        }

        // Check if blockquote
        if (trimmed.startsWith("> ")) {
          const blockContent = trimmed.replace(/^>\s?/, "").trim();
          return (
            <blockquote key={pIdx} className="border-l-4 border-indigo-500 pl-4 py-1 italic text-slate-400 my-3 bg-slate-900/30 rounded-r">
              {parseInlineStyles(blockContent)}
            </blockquote>
          );
        }

        return <p key={pIdx}>{parseInlineStyles(trimmed)}</p>;
      })}
    </div>
  );
}

// Helper to parse bold, code, and links inline
function parseInlineStyles(text: string) {
  // Regex pattern to catch bold, inline code, and markdown links
  const regex = /(\*\*.*?\*\*|`.*?`|\[.*?\]\(.*?\))/g;
  const parts = text.split(regex);

  if (parts.length === 1) return text;

  return parts.map((part, index) => {
    // Bold: **text**
    if (part.startsWith("**") && part.endsWith("**")) {
      return (
        <strong key={index} className="font-bold text-white">
          {part.slice(2, -2)}
        </strong>
      );
    }
    // Code: `code`
    if (part.startsWith("`") && part.endsWith("`")) {
      return (
        <code key={index} className="text-rose-400 bg-slate-900/80 border border-slate-800 px-1.5 py-0.5 rounded font-mono text-sm mx-0.5">
          {part.slice(1, -1)}
        </code>
      );
    }
    // Markdown Link: [text](url)
    const linkMatch = part.match(/\[(.*?)\]\((.*?)\)/);
    if (linkMatch) {
      const [_, linkText, url] = linkMatch;
      return (
        <a
          key={index}
          href={url}
          target="_blank"
          rel="noopener noreferrer"
          className="text-indigo-400 hover:text-indigo-300 font-semibold underline decoration-indigo-400/50 decoration-2 underline-offset-2 transition-all hover:decoration-indigo-300 inline-flex items-center gap-0.5"
        >
          {linkText}
          <ExternalLink className="h-3 w-3 inline-block" />
        </a>
      );
    }

    return part;
  });
}

const DEFAULT_GROQ_MODEL = "llama-3.3-70b-versatile";
const VALID_GROQ_MODELS = new Set([
  "llama-3.3-70b-versatile",
  "llama-3.1-8b-instant",
  "meta-llama/llama-4-scout-17b-16e-instruct",
  "qwen/qwen3-32b",
  "custom",
]);

function validateModel(model: string | undefined): string {
  if (!model || !VALID_GROQ_MODELS.has(model)) return DEFAULT_GROQ_MODEL;
  return model;
}

export default function ChatApp() {
  // Navigation & UI Layout State
  const [sidebarOpen, setSidebarOpen] = useState(true);
  const [activeTab, setActiveTab] = useState<"chat" | "settings">("chat");

  // Core Chat State
  const [sessions, setSessions] = useState<ChatSession[]>([]);
  const [currentSessionId, setCurrentSessionId] = useState<string>("");
  const [messages, setMessages] = useState<Message[]>([]);
  const [input, setInput] = useState("");
  const [isStreaming, setIsStreaming] = useState(false);

  // Configuration State
  const [apiBaseUrl, setApiBaseUrl] = useState("/api/v1"); // Proxied through Next.js rewrites by default
  const [backendBaseUrl, setBackendBaseUrl] = useState("http://localhost:8000"); // Actual backend URL
  const [ragMode, setRagMode] = useState<"Standard" | "Agentic">("Standard");
  const [model, setModel] = useState(DEFAULT_GROQ_MODEL);
  const [customModel, setCustomModel] = useState("");
  const [topK, setTopK] = useState(5);
  const [useHybrid, setUseHybrid] = useState(true);

  // Auxiliary UI States
  const [backendStatus, setBackendStatus] = useState<"checking" | "online" | "offline">("checking");
  const [selectedSource, setSelectedSource] = useState<Source | null>(null);

  // Feedback comment modal state
  const [showFeedbackModal, setShowFeedbackModal] = useState(false);
  const [feedbackMessageId, setFeedbackMessageId] = useState<string | null>(null);
  const [feedbackComment, setFeedbackComment] = useState("");
  const [feedbackScore, setFeedbackScore] = useState<number>(-1.0);
  const [submittingFeedback, setSubmittingFeedback] = useState(false);

  // Toast notifications
  const [toastMessage, setToastMessage] = useState<string | null>(null);

  // Refs for UI scroll & element locking
  const messagesEndRef = useRef<HTMLDivElement>(null);
  const chatInputRef = useRef<HTMLTextAreaElement>(null);

  // Example legal prompts
  const exampleQueries = [
    "What is the standard for summary judgment?",
    "Explain the doctrine of qualified immunity",
    "What are the elements of negligence in torts?",
    "How does the Fourth Amendment apply to searches?",
  ];

  // Ping backend to check health
  const checkBackendHealth = async (url: string) => {
    setBackendStatus("checking");
    try {
      const response = await fetch(`${url}/api/v1/health`, {
        method: "GET",
        headers: { "Content-Type": "application/json" },
        signal: AbortSignal.timeout(3000), // Timeout after 3 seconds
      }).catch(() => null);

      if (response && response.ok) {
        setBackendStatus("online");
      } else {
        // Fallback check to direct localhost just in case next rewrites are bootstrapping
        const fallbackResponse = await fetch("http://127.0.0.1:8000/api/v1/health", {
          method: "GET",
          headers: { "Content-Type": "application/json" },
          signal: AbortSignal.timeout(2000),
        }).catch(() => null);

        if (fallbackResponse && fallbackResponse.ok) {
          setBackendStatus("online");
        } else {
          setBackendStatus("offline");
        }
      }
    } catch {
      setBackendStatus("offline");
    }
  };

  // Load chat sessions from localstorage on mount
  useEffect(() => {
    const savedSessions = localStorage.getItem("legal_rag_sessions");
    if (savedSessions) {
      try {
        const parsed = JSON.parse(savedSessions) as ChatSession[];
        setSessions(parsed);
        if (parsed.length > 0) {
          const mostRecent = parsed.sort((a, b) => b.createdAt - a.createdAt)[0];
          setCurrentSessionId(mostRecent.id);
          setMessages(mostRecent.messages);
          setRagMode(mostRecent.ragMode || "Standard");
          setModel(validateModel(mostRecent.model));
          setTopK(mostRecent.topK || 5);
          setUseHybrid(mostRecent.useHybrid !== undefined ? mostRecent.useHybrid : true);
        } else {
          createNewSession();
        }
      } catch (e) {
        createNewSession();
      }
    } else {
      createNewSession();
    }
    checkBackendHealth(window.location.origin);
  }, []);

  // Save sessions to localstorage when they change
  useEffect(() => {
    if (sessions.length > 0) {
      localStorage.setItem("legal_rag_sessions", JSON.stringify(sessions));
    }
  }, [sessions]);

  // Sync scroll on new messages
  useEffect(() => {
    messagesEndRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages, isStreaming]);

  // Show dynamic toast helper
  const triggerToast = (msg: string) => {
    setToastMessage(msg);
    setTimeout(() => {
      setToastMessage(null);
    }, 3500);
  };

  // Create a clean new session
  const createNewSession = () => {
    const newSession: ChatSession = {
      id: Math.random().toString(36).substring(7),
      title: `Legal Q&A — ${new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' })}`,
      messages: [],
      ragMode,
      model,
      topK,
      useHybrid,
      createdAt: Date.now(),
    };

    setSessions((prev) => [newSession, ...prev]);
    setCurrentSessionId(newSession.id);
    setMessages([]);
    setInput("");
    if (chatInputRef.current) chatInputRef.current.focus();
  };

  // Load a session from list
  const loadSession = (session: ChatSession) => {
    setCurrentSessionId(session.id);
    setMessages(session.messages);
    setRagMode(session.ragMode);
    setModel(validateModel(session.model));
    setTopK(session.topK);
    setUseHybrid(session.useHybrid);
    setInput("");
  };

  // Delete a session
  const deleteSession = (e: React.MouseEvent, id: string) => {
    e.stopPropagation();
    const filtered = sessions.filter((s) => s.id !== id);
    setSessions(filtered);

    if (currentSessionId === id) {
      if (filtered.length > 0) {
        loadSession(filtered[0]);
      } else {
        createNewSession();
      }
    }
  };

  // Update active session in states and save
  const updateActiveSessionMessages = (newMsgs: Message[]) => {
    setMessages(newMsgs);
    setSessions((prev) =>
      prev.map((s) => {
        if (s.id === currentSessionId) {
          // If first user message, update the session title
          const firstUserMsg = newMsgs.find((m) => m.role === "user");
          const title = firstUserMsg
            ? (firstUserMsg.content.length > 30 ? firstUserMsg.content.substring(0, 27) + "..." : firstUserMsg.content)
            : s.title;
          return { ...s, messages: newMsgs, title };
        }
        return s;
      })
    );
  };

  // Streaming query execution
  const handleQuerySubmit = async (queryText: string) => {
    if (!queryText.trim() || isStreaming) return;

    setInput("");
    const userMessageId = Math.random().toString(36).substring(7);
    const assistantMessageId = Math.random().toString(36).substring(7);

    const newUserMsg: Message = {
      id: userMessageId,
      role: "user",
      content: queryText,
    };

    const newAssistantMsg: Message = {
      id: assistantMessageId,
      role: "assistant",
      content: "",
      loading: true,
    };

    const updatedMessages = [...messages, newUserMsg, newAssistantMsg];
    updateActiveSessionMessages(updatedMessages);
    setIsStreaming(true);

    const selectedModel = model === "custom" && customModel ? customModel : model;

    try {
      if (ragMode === "Agentic") {
        // --- Agentic RAG Mode (Non-streaming but detailed reasoning steps) ---
        // Display intermediate analyzing state
        newAssistantMsg.content = "🔍 Analyzing legal scope and fetching authoritative precedents...";
        updateActiveSessionMessages([...messages, newUserMsg, newAssistantMsg]);

        const response = await fetch(`${apiBaseUrl}/ask-agentic-legal`, {
          method: "POST",
          headers: {
            "Content-Type": "application/json",
          },
          body: JSON.stringify({
            question: queryText,
            model: selectedModel,
          }),
        });

        if (!response.ok) {
          throw new Error(`HTTP standard response code failure: ${response.status}`);
        }

        const data = await response.json();

        // Populate full completed response
        const formattedAnswer = data.answer || "Could not generate a legal answer.";
        const sources = data.sources || [];
        const reasoningSteps = data.reasoning_steps || [];
        const isInScope = data.is_in_scope !== undefined ? data.is_in_scope : true;
        const traceId = data.trace_id || "";

        const finishedAssistantMsg: Message = {
          id: assistantMessageId,
          role: "assistant",
          content: formattedAnswer,
          sources: sources,
          reasoning_steps: reasoningSteps,
          is_in_scope: isInScope,
          trace_id: traceId,
          loading: false,
        };

        updateActiveSessionMessages([...messages, newUserMsg, finishedAssistantMsg]);
      } else {
        // --- Standard RAG Mode (Smooth streaming via SSE) ---
        const response = await fetch(`${apiBaseUrl}/stream-legal`, {
          method: "POST",
          headers: {
            "Content-Type": "application/json",
          },
          body: JSON.stringify({
            question: queryText,
            top_k: topK,
            use_hybrid: useHybrid,
            model: selectedModel,
          }),
        });

        if (!response.ok) {
          throw new Error(`HTTP streaming response code failure: ${response.status}`);
        }

        const reader = response.body?.getReader();
        if (!reader) {
          throw new Error("Unable to retrieve readable stream reader from network socket.");
        }

        const decoder = new TextDecoder("utf-8");
        let buffer = "";
        let accumulatedText = "";
        let retrievedSources: Source[] = [];
        let disclaimerText = "";

        while (true) {
          const { done, value } = await reader.read();
          if (done) break;

          buffer += decoder.decode(value, { stream: true });
          const lines = buffer.split("\n");

          // Hold the last unfinished line in the buffer
          buffer = lines.pop() || "";

          for (const line of lines) {
            const trimmedLine = line.trim();
            if (!trimmedLine || !trimmedLine.startsWith("data: ")) continue;

            const jsonStr = trimmedLine.slice(6).trim();
            if (!jsonStr) continue;

            try {
              const event = JSON.parse(jsonStr);

              if (event.type === "sources") {
                retrievedSources = event.content || [];
              } else if (event.type === "token") {
                accumulatedText += event.content;
                // Dynamically update the streaming content in view
                updateActiveSessionMessages([
                  ...messages,
                  newUserMsg,
                  {
                    id: assistantMessageId,
                    role: "assistant",
                    content: accumulatedText,
                    sources: retrievedSources,
                    loading: false,
                  },
                ]);
              } else if (event.type === "disclaimer") {
                disclaimerText = event.content;
              } else if (event.type === "error") {
                accumulatedText += `\n\n❌ **Error during generation:** ${event.content}`;
                updateActiveSessionMessages([
                  ...messages,
                  newUserMsg,
                  {
                    id: assistantMessageId,
                    role: "assistant",
                    content: accumulatedText,
                    sources: retrievedSources,
                    loading: false,
                  },
                ]);
              } else if (event.type === "done") {
                break;
              }
            } catch (err) {
              console.error("Error parsing stream line event details:", err);
            }
          }
        }

        // Add final wrap-up once stream ends
        const finalContent = disclaimerText
          ? `${accumulatedText}\n\n*${disclaimerText}*`
          : accumulatedText;

        updateActiveSessionMessages([
          ...messages,
          newUserMsg,
          {
            id: assistantMessageId,
            role: "assistant",
            content: finalContent,
            sources: retrievedSources,
            loading: false,
          },
        ]);
      }
    } catch (e: any) {
      console.error("Exception handling Legal Q&A query:", e);
      updateActiveSessionMessages([
        ...messages,
        newUserMsg,
        {
          id: assistantMessageId,
          role: "assistant",
          content: `❌ **Failed to connect or fetch response.**\n\n${e.message || "Connection timeout."}\n\nPlease ensure your Legal RAG FastAPI backend server is active at \`${backendBaseUrl}\` and that OpenSearch services are fully running.`,
          loading: false,
        },
      ]);
    } finally {
      setIsStreaming(false);
    }
  };

  // Submit feedback rating score to Langfuse (POST /api/v1/feedback)
  const submitFeedbackRating = async (msgId: string, traceId: string, ratingScore: number, optionalComment: string = "") => {
    setSubmittingFeedback(true);
    try {
      const response = await fetch(`${apiBaseUrl}/feedback`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          trace_id: traceId,
          score: ratingScore,
          feedback_type: ratingScore === 1.0 ? "thumbs_up" : "thumbs_down",
          comment: optionalComment || undefined,
        }),
      });

      if (response.ok) {
        // Update states to reflect submitted rating
        const updatedMsgs = messages.map((m) => {
          if (m.id === msgId) {
            return {
              ...m,
              feedbackSubmitted: true,
              feedbackScore: ratingScore,
            };
          }
          return m;
        });
        updateActiveSessionMessages(updatedMsgs);
        triggerToast("Thank you! Feedback recorded in Langfuse.");
      } else {
        const errorData = await response.json().catch(() => null);
        const errMsg = errorData?.detail || "Feedback gateway transmission issue.";
        triggerToast(`⚠️ Feedback could not be saved: ${errMsg}`);
      }
    } catch (err: any) {
      triggerToast(`⚠️ Connectivity error submitting feedback: ${err.message}`);
    } finally {
      setSubmittingFeedback(false);
      setShowFeedbackModal(false);
      setFeedbackMessageId(null);
      setFeedbackComment("");
    }
  };

  // Handle thumbs up clicked
  const handleThumbsUp = (msgId: string, traceId: string) => {
    if (!traceId) {
      triggerToast("Mock Mode: Langfuse trace ID missing on standard streaming messages.");
      // Just record locally
      const updatedMsgs = messages.map((m) => {
        if (m.id === msgId) return { ...m, feedbackSubmitted: true, feedbackScore: 1.0 };
        return m;
      });
      updateActiveSessionMessages(updatedMsgs);
      return;
    }
    submitFeedbackRating(msgId, traceId, 1.0);
  };

  // Open Thumbs Down details dialog modal
  const handleThumbsDownClick = (msgId: string, traceId: string) => {
    setFeedbackMessageId(msgId);
    setFeedbackScore(-1.0);

    if (!traceId) {
      triggerToast("Mock Mode: Message does not have a trace ID, but recording feedback locally.");
    }

    setShowFeedbackModal(true);
  };

  // Submit comment from the thumbs down modal
  const handleModalFeedbackSubmit = () => {
    if (!feedbackMessageId) return;
    const msg = messages.find((m) => m.id === feedbackMessageId);
    const traceId = msg?.trace_id || "";

    if (!traceId) {
      // Local Mock fallback
      const updatedMsgs = messages.map((m) => {
        if (m.id === feedbackMessageId) {
          return {
            ...m,
            feedbackSubmitted: true,
            feedbackScore: -1.0,
          };
        }
        return m;
      });
      updateActiveSessionMessages(updatedMsgs);
      triggerToast("Local feedback saved successfully.");
      setShowFeedbackModal(false);
      setFeedbackMessageId(null);
      setFeedbackComment("");
      return;
    }

    submitFeedbackRating(feedbackMessageId, traceId, -1.0, feedbackComment);
  };

  // Sync Slider values
  const handleTopKChange = (val: number) => {
    setTopK(val);
    setSessions((prev) => prev.map((s) => s.id === currentSessionId ? { ...s, topK: val } : s));
  };

  const handleHybridChange = (val: boolean) => {
    setUseHybrid(val);
    setSessions((prev) => prev.map((s) => s.id === currentSessionId ? { ...s, useHybrid: val } : s));
  };

  const handleRagModeChange = (val: "Standard" | "Agentic") => {
    setRagMode(val);
    setSessions((prev) => prev.map((s) => s.id === currentSessionId ? { ...s, ragMode: val } : s));
  };

  const handleModelChange = (val: string) => {
    setModel(val);
    setSessions((prev) => prev.map((s) => s.id === currentSessionId ? { ...s, model: val } : s));
  };

  return (
    <div className="flex h-screen w-screen overflow-hidden bg-slate-950 text-slate-100 font-sans relative">

      {/* Toast Notification */}
      {toastMessage && (
        <div className="absolute top-5 right-5 z-50 bg-slate-900 border border-indigo-500/50 shadow-[0_0_20px_rgba(99,102,241,0.3)] text-indigo-200 px-4 py-3 rounded-xl flex items-center gap-2.5 animate-slide-in">
          <Info className="h-5 w-5 text-indigo-400" />
          <span className="text-sm font-medium">{toastMessage}</span>
        </div>
      )}

      {/* BACKGROUND GRAPHIC */}
      <div className="absolute inset-0 pointer-events-none legal-grid-bg opacity-40 z-0"></div>
      <div className="absolute -top-40 -left-40 w-96 h-96 bg-indigo-600/10 rounded-full blur-[120px] pointer-events-none z-0 animate-glow"></div>
      <div className="absolute bottom-10 right-10 w-80 h-80 bg-blue-600/5 rounded-full blur-[100px] pointer-events-none z-0"></div>

      {/* SIDEBAR CONTAINER */}
      <aside
        className={`${sidebarOpen ? "w-80" : "w-0 lg:w-16"
          } transition-all duration-300 bg-slate-900/80 backdrop-blur-xl border-r border-slate-800/80 flex flex-col z-30 shrink-0 overflow-hidden h-full`}
      >
        {/* Sidebar Header */}
        <div className="h-16 flex items-center justify-between px-4 border-b border-slate-800/80 shrink-0">
          {sidebarOpen ? (
            <div className="flex items-center gap-2.5">
              <div className="p-1.5 rounded-lg bg-indigo-500/10 border border-indigo-500/20 text-indigo-400">
                <Scale className="h-5 w-5" />
              </div>
              <span className="font-bold text-lg tracking-wider bg-gradient-to-r from-white via-slate-200 to-indigo-400 bg-clip-text text-transparent">
                JURIS RAG
              </span>
            </div>
          ) : (
            <div className="mx-auto text-indigo-400">
              <Scale className="h-5 w-5" />
            </div>
          )}

          {sidebarOpen && (
            <button
              onClick={() => setSidebarOpen(false)}
              className="p-1.5 hover:bg-slate-800 rounded-lg text-slate-400 hover:text-slate-200 transition-colors"
              title="Collapse Sidebar"
            >
              <ChevronLeft className="h-4 w-4" />
            </button>
          )}
        </div>

        {/* Action Button: New Chat */}
        <div className="p-3 shrink-0">
          <button
            onClick={createNewSession}
            disabled={isStreaming}
            className={`w-full py-2.5 px-4 rounded-xl font-medium text-sm flex items-center transition-all bg-indigo-600 hover:bg-indigo-500 text-white shadow-[0_0_15px_rgba(99,102,241,0.3)] disabled:opacity-50 disabled:cursor-not-allowed ${sidebarOpen ? "justify-center gap-2" : "justify-center"
              }`}
            title="Create New Session"
          >
            <Plus className="h-4 w-4" />
            {sidebarOpen && <span>New Precedent Search</span>}
          </button>
        </div>

        {/* Tab Controls (Only when sidebar open) */}
        {sidebarOpen && (
          <div className="px-3 py-1 flex border-b border-slate-800/80 gap-1 text-xs font-semibold shrink-0">
            <button
              onClick={() => setActiveTab("chat")}
              className={`flex-1 py-1.5 rounded-lg text-center transition-all ${activeTab === "chat"
                  ? "bg-slate-800 text-indigo-400 border border-slate-700/50"
                  : "text-slate-400 hover:text-slate-200"
                }`}
            >
              Recent Searches
            </button>
            <button
              onClick={() => setActiveTab("settings")}
              className={`flex-1 py-1.5 rounded-lg text-center transition-all ${activeTab === "settings"
                  ? "bg-slate-800 text-indigo-400 border border-slate-700/50"
                  : "text-slate-400 hover:text-slate-200"
                }`}
            >
              Engine Tuning
            </button>
          </div>
        )}

        {/* Sidebar Body */}
        <div className="flex-1 overflow-y-auto p-3 space-y-4">
          {!sidebarOpen ? (
            // Collapsed view icons
            <div className="flex flex-col items-center gap-5 pt-3">
              <button
                onClick={() => {
                  setSidebarOpen(true);
                  setActiveTab("chat");
                }}
                className="p-2 bg-slate-800/80 hover:bg-slate-700 rounded-xl text-slate-300 hover:text-white"
                title="Recent Searches"
              >
                <MessageSquare className="h-4 w-4" />
              </button>
              <button
                onClick={() => {
                  setSidebarOpen(true);
                  setActiveTab("settings");
                }}
                className="p-2 bg-slate-800/80 hover:bg-slate-700 rounded-xl text-slate-300 hover:text-white"
                title="Engine Settings"
              >
                <Settings className="h-4 w-4" />
              </button>
            </div>
          ) : activeTab === "chat" ? (
            // Session list
            <div className="space-y-1.5">
              {sessions.length === 0 ? (
                <div className="text-center py-8 text-slate-500 text-xs font-medium">
                  No past sessions
                </div>
              ) : (
                sessions.map((s) => (
                  <div
                    key={s.id}
                    onClick={() => !isStreaming && loadSession(s)}
                    className={`group w-full py-2.5 px-3 rounded-xl flex items-center justify-between text-left text-sm cursor-pointer transition-all border ${currentSessionId === s.id
                        ? "bg-slate-800 border-indigo-500/30 text-indigo-300"
                        : "bg-slate-900/30 border-transparent text-slate-400 hover:text-slate-200 hover:bg-slate-800/30"
                      } ${isStreaming ? "opacity-50 cursor-not-allowed" : ""}`}
                  >
                    <div className="flex items-center gap-2.5 truncate flex-1 min-w-0 pr-2">
                      <MessageSquare className={`h-4 w-4 shrink-0 ${currentSessionId === s.id ? "text-indigo-400" : "text-slate-500"}`} />
                      <span className="truncate font-medium">{s.title}</span>
                    </div>
                    <button
                      disabled={isStreaming}
                      onClick={(e) => deleteSession(e, s.id)}
                      className="p-1 hover:bg-slate-700 rounded text-slate-500 hover:text-rose-400 opacity-0 group-hover:opacity-100 transition-all"
                      title="Delete Session"
                    >
                      <Trash2 className="h-3 w-3" />
                    </button>
                  </div>
                ))
              )}
            </div>
          ) : (
            // Interactive Engine Settings Form
            <div className="space-y-4 text-sm animate-fade-in">
              {/* RAG Mode Toggle */}
              <div className="space-y-2">
                <label className="text-xs font-semibold text-slate-400 tracking-wider flex items-center gap-1.5">
                  <Layers className="h-3 w-3 text-indigo-400" /> RAG STRATEGY
                </label>
                <div className="grid grid-cols-2 gap-1 bg-slate-950 p-1 rounded-xl border border-slate-800">
                  <button
                    onClick={() => handleRagModeChange("Standard")}
                    className={`py-1.5 rounded-lg text-xs font-medium text-center transition-all ${ragMode === "Standard"
                        ? "bg-indigo-600 text-white shadow-md"
                        : "text-slate-400 hover:text-slate-200"
                      }`}
                  >
                    Standard (Stream)
                  </button>
                  <button
                    onClick={() => handleRagModeChange("Agentic")}
                    className={`py-1.5 rounded-lg text-xs font-medium text-center transition-all ${ragMode === "Agentic"
                        ? "bg-indigo-600 text-white shadow-md"
                        : "text-slate-400 hover:text-slate-200"
                      }`}
                  >
                    Agentic (Reason)
                  </button>
                </div>
                <p className="text-[10px] text-slate-500 leading-relaxed">
                  {ragMode === "Standard"
                    ? "Retrieves sources and streams response instantly using prompt augmentation."
                    : "Employs an agent workflow with scope guardrails, relevance grading, and reasoning logs."}
                </p>
              </div>

              {/* Model Select */}
              <div className="space-y-2">
                <label className="text-xs font-semibold text-slate-400 tracking-wider flex items-center gap-1.5">
                  <Cpu className="h-3 w-3 text-indigo-400" /> GROQ LLM MODEL
                </label>
                <select
                  value={model}
                  onChange={(e) => handleModelChange(e.target.value)}
                  className="w-full bg-slate-950 border border-slate-800 hover:border-slate-700 text-slate-200 py-2 px-3 rounded-xl focus:outline-none focus:ring-1 focus:ring-indigo-500 text-xs font-medium"
                >
                  <option value="llama-3.3-70b-versatile">Llama 3.3 70B Versatile</option>
                  <option value="llama-3.1-8b-instant">Llama 3.1 8B Instant</option>
                  <option value="meta-llama/llama-4-scout-17b-16e-instruct">Llama 4 Scout 17B</option>
                  <option value="qwen/qwen3-32b">Qwen 3 32B</option>
                  <option value="custom">-- Custom Override --</option>
                </select>
                {model === "custom" && (
                  <input
                    type="text"
                    placeholder="Enter custom Groq model ID..."
                    value={customModel}
                    onChange={(e) => setCustomModel(e.target.value)}
                    className="w-full bg-slate-950 border border-slate-800 text-slate-200 py-1.5 px-3 rounded-xl focus:outline-none focus:ring-1 focus:ring-indigo-500 text-xs mt-1"
                  />
                )}
              </div>

              {/* Document Count Slider */}
              <div className="space-y-2">
                <div className="flex justify-between text-xs font-semibold text-slate-400">
                  <span className="flex items-center gap-1.5">
                    <Database className="h-3 w-3 text-indigo-400" /> DOCUMENT COUNT (K)
                  </span>
                  <span className="text-indigo-400">{topK} Docs</span>
                </div>
                <input
                  type="range"
                  min="3"
                  max="10"
                  value={topK}
                  onChange={(e) => handleTopKChange(parseInt(e.target.value))}
                  className="w-full accent-indigo-500 bg-slate-950 cursor-pointer h-1 rounded"
                />
                <p className="text-[10px] text-slate-500 leading-relaxed">
                  Controls how many relevant case chunks are retrieved from OpenSearch to build context.
                </p>
              </div>

              {/* Hybrid Search Toggle */}
              <div className="flex items-center justify-between p-2.5 bg-slate-950 border border-slate-800 rounded-xl">
                <div className="flex items-center gap-2">
                  <Sliders className="h-4 w-4 text-indigo-400" />
                  <div className="flex flex-col">
                    <span className="text-xs font-semibold text-slate-300">Unified Hybrid Search</span>
                    <span className="text-[9px] text-slate-500">Combine Sparse BM25 + Dense KNN</span>
                  </div>
                </div>
                <input
                  type="checkbox"
                  checked={useHybrid}
                  onChange={(e) => handleHybridChange(e.target.checked)}
                  className="h-4 w-4 rounded border-slate-800 text-indigo-600 bg-slate-950 focus:ring-indigo-500"
                />
              </div>

              {/* API Tuning Endpoint */}
              <div className="border-t border-slate-800 pt-3 space-y-2">
                <label className="text-xs font-semibold text-slate-400 tracking-wider flex items-center gap-1.5">
                  <Globe className="h-3 w-3 text-indigo-400" /> GATEWAY ENDPOINT
                </label>
                <input
                  type="text"
                  value={apiBaseUrl}
                  onChange={(e) => setApiBaseUrl(e.target.value)}
                  placeholder="/api/v1"
                  className="w-full bg-slate-950 border border-slate-800 text-slate-200 py-1.5 px-3 rounded-xl focus:outline-none focus:ring-1 focus:ring-indigo-500 text-xs font-mono"
                />
                <div className="flex items-center gap-1.5 justify-between">
                  <div className="flex items-center gap-1">
                    <div
                      className={`h-2 w-2 rounded-full ${backendStatus === "online"
                          ? "bg-emerald-500 animate-pulse"
                          : backendStatus === "offline"
                            ? "bg-rose-500"
                            : "bg-amber-500 animate-pulse"
                        }`}
                    ></div>
                    <span className="text-[10px] font-semibold text-slate-400 capitalize">
                      {backendStatus === "online" ? "Gateway Live" : backendStatus === "offline" ? "No Gateway Connection" : "Pinging Gateway..."}
                    </span>
                  </div>
                  <button
                    onClick={() => checkBackendHealth(window.location.origin)}
                    className="p-1 hover:bg-slate-800 rounded text-slate-400 hover:text-white"
                    title="Re-verify Health"
                  >
                    <RefreshCw className="h-3.5 w-3.5" />
                  </button>
                </div>
              </div>
            </div>
          )}
        </div>

        {/* Sidebar Footer */}
        {sidebarOpen && (
          <div className="p-3 border-t border-slate-800/80 shrink-0 text-[10px] text-slate-500 text-center flex flex-col gap-1.5">
            <div>⚖️ Legal RAG System v0.1.0</div>
            <div className="flex items-center justify-center gap-1 text-indigo-500">
              <span>Next.js Engine Client</span>
            </div>
          </div>
        )}
      </aside>

      {/* MAIN VIEW AREA */}
      <main className="flex-1 flex flex-col overflow-hidden h-full z-10">

        {/* Top Header */}
        <header className="h-16 border-b border-slate-800/80 bg-slate-950/80 backdrop-blur-xl flex items-center justify-between px-4 sm:px-6 z-20 shrink-0">
          <div className="flex items-center gap-3">
            {!sidebarOpen && (
              <button
                onClick={() => setSidebarOpen(true)}
                className="p-1.5 hover:bg-slate-800 rounded-lg text-slate-400 hover:text-slate-200 transition-colors"
                title="Expand Sidebar"
              >
                <ChevronRight className="h-4 w-4" />
              </button>
            )}
            <div className="flex flex-col">
              <div className="flex items-center gap-2">
                <h1 className="font-bold text-slate-100 text-sm sm:text-base">Judicial Precedent Workbench</h1>
                <span className={`px-2 py-0.5 rounded-full text-[10px] font-bold ${ragMode === "Agentic"
                    ? "bg-indigo-500/10 text-indigo-400 border border-indigo-500/20"
                    : "bg-slate-800 text-slate-400 border border-slate-700"
                  }`}>
                  {ragMode} RAG
                </span>
              </div>
              <span className="text-[10px] text-slate-400 font-medium hidden sm:inline">
                OpenSearch Unified Hybrid Search · Groq {model === "custom" && customModel ? customModel : model}
              </span>
            </div>
          </div>

          {/* Quick status bar */}
          <div className="flex items-center gap-3">
            <div className="flex items-center gap-1.5 bg-slate-900 border border-slate-800 px-3 py-1 rounded-xl">
              <div className={`h-1.5 w-1.5 rounded-full ${backendStatus === "online" ? "bg-emerald-500" : "bg-rose-500"}`}></div>
              <span className="text-[10px] font-semibold text-slate-300">
                {backendStatus === "online" ? "Connected" : "Offline"}
              </span>
            </div>
          </div>
        </header>

        {/* MESSAGE LOG SCROLLER */}
        <div className="flex-1 overflow-y-auto p-4 sm:p-6 space-y-6">
          {messages.length === 0 ? (
            // Welcome workspace dashboard
            <div className="max-w-2xl mx-auto h-full flex flex-col justify-center items-center py-10 space-y-8 animate-fade-in">
              <div className="flex flex-col items-center space-y-3 text-center">
                <div className="p-4 rounded-full bg-indigo-600/10 border border-indigo-500/20 text-indigo-400 shadow-[0_0_30px_rgba(99,102,241,0.2)] animate-pulse">
                  <Scale className="h-10 w-10" />
                </div>
                <h2 className="text-2xl font-bold text-white tracking-wide">Supreme Court Precedent Engine</h2>
                <p className="text-sm text-slate-400 max-w-md leading-relaxed">
                  Query legal opinions, analyze federal jurisprudential doctrines, and extract cited judicial authorities.
                </p>
              </div>

              {/* RAG Mode Overview */}
              <div className="grid grid-cols-1 sm:grid-cols-2 gap-4 w-full">
                <div
                  onClick={() => handleRagModeChange("Standard")}
                  className={`p-4 rounded-2xl border transition-all cursor-pointer text-left ${ragMode === "Standard"
                      ? "bg-slate-900/60 border-indigo-500/30 shadow-[0_0_20px_rgba(99,102,241,0.1)]"
                      : "bg-slate-900/20 border-slate-800 hover:border-slate-700"
                    }`}
                >
                  <div className="flex items-center gap-2 text-indigo-400 mb-1.5">
                    <Sparkles className="h-4 w-4" />
                    <span className="text-xs font-bold tracking-wider">STANDARD STREAMING</span>
                  </div>
                  <p className="text-[11px] text-slate-400 leading-relaxed">
                    Instantly streams synthesis answers backed by citations from OpenSearch indexes. Optimized for fast reference searches.
                  </p>
                </div>
                <div
                  onClick={() => handleRagModeChange("Agentic")}
                  className={`p-4 rounded-2xl border transition-all cursor-pointer text-left ${ragMode === "Agentic"
                      ? "bg-slate-900/60 border-indigo-500/30 shadow-[0_0_20px_rgba(99,102,241,0.1)]"
                      : "bg-slate-900/20 border-slate-800 hover:border-slate-700"
                    }`}
                >
                  <div className="flex items-center gap-2 text-indigo-400 mb-1.5">
                    <Layers className="h-4 w-4" />
                    <span className="text-xs font-bold tracking-wider">COGNITIVE AGENTIC</span>
                  </div>
                  <p className="text-[11px] text-slate-400 leading-relaxed">
                    Evaluates legal scope guardrails, grades document relevancy, re-writes queries, and formats raw logs for absolute transparency.
                  </p>
                </div>
              </div>

              {/* Warning Disclaimer Box */}
              <div className="p-3 bg-amber-500/5 border border-amber-500/25 rounded-2xl flex items-start gap-3 w-full text-left">
                <AlertTriangle className="h-5 w-5 text-amber-500 shrink-0 mt-0.5 animate-pulse" />
                <div className="text-[11px] text-amber-200/80 leading-relaxed">
                  <strong className="text-amber-400 block mb-0.5">Academic Research Sandbox:</strong>
                  The generation engine is backed by local vector indices and OpenSearch cluster records. Not legal counsel. Always verify authorities.
                </div>
              </div>

              {/* Standard Prompt Pills */}
              <div className="w-full space-y-2.5">
                <span className="text-xs font-bold text-slate-400 tracking-wider flex items-center gap-1.5">
                  <BookOpen className="h-3.5 w-3.5 text-indigo-400" /> EXPLORE COMMON TOPICS
                </span>
                <div className="grid grid-cols-1 sm:grid-cols-2 gap-2">
                  {exampleQueries.map((q, idx) => (
                    <button
                      key={idx}
                      onClick={() => handleQuerySubmit(q)}
                      className="py-2.5 px-4 bg-slate-900/40 hover:bg-slate-900/80 border border-slate-800 hover:border-indigo-500/30 rounded-xl text-left text-xs font-medium text-slate-300 hover:text-indigo-200 transition-all truncate"
                    >
                      {q}
                    </button>
                  ))}
                </div>
              </div>
            </div>
          ) : (
            // Active chat log
            <div className="max-w-3xl mx-auto space-y-6">
              {messages.map((m) => (
                <div
                  key={m.id}
                  className={`flex flex-col space-y-2.5 animate-slide-in ${m.role === "user" ? "items-end" : "items-start"
                    }`}
                >
                  {/* Message Bubble Header Label */}
                  <div className="flex items-center gap-2 text-[10px] font-bold text-slate-400 tracking-wider px-1">
                    {m.role === "user" ? (
                      <span>COUNSELOR QUESTION</span>
                    ) : (
                      <span className="flex items-center gap-1 text-indigo-400">
                        <Scale className="h-3 w-3" /> PRECEDE-ENGINE RESPONSE
                      </span>
                    )}
                  </div>

                  {/* Bubble body */}
                  <div
                    className={`max-w-full rounded-2xl p-4 sm:p-5 border transition-all ${m.role === "user"
                        ? "bg-indigo-600/10 border-indigo-500/30 text-slate-100 shadow-[0_4px_20px_rgba(99,102,241,0.08)]"
                        : "bg-slate-900/40 border-slate-800/80 text-slate-200 shadow-[0_4px_25px_rgba(15,23,42,0.3)]"
                      }`}
                  >
                    {/* Content text */}
                    {m.loading ? (
                      <div className="flex items-center gap-2.5 py-1 text-sm text-slate-400">
                        <RefreshCw className="h-4 w-4 animate-spin text-indigo-400" />
                        <span>Synthesizing precedent records...</span>
                      </div>
                    ) : (
                      <div className="space-y-4">
                        <LegalMarkdown text={m.content} />

                        {/* Cognitive reasoning steps (Agentic RAG) */}
                        {m.reasoning_steps && m.reasoning_steps.length > 0 && (
                          <div className="border-t border-slate-800/80 pt-4 mt-4 space-y-3">
                            <details className="group">
                              <summary className="text-xs font-semibold text-indigo-400 cursor-pointer select-none hover:text-indigo-300 transition-colors flex items-center gap-2">
                                <Search className="h-3.5 w-3.5 group-open:rotate-90 transition-transform" />
                                <span>Cognitive Reasoning Timeline ({m.reasoning_steps.length} Steps)</span>
                                {m.is_in_scope === false && (
                                  <span className="px-1.5 py-0.5 rounded-full text-[9px] bg-rose-500/10 text-rose-400 border border-rose-500/20">
                                    Outside Legal Scope
                                  </span>
                                )}
                              </summary>

                              <div className="pl-3.5 pt-3 border-l border-indigo-500/20 ml-1.5 space-y-3 animate-fade-in">
                                {m.reasoning_steps.map((step, idx) => (
                                  <div key={idx} className="relative pl-4 text-xs text-slate-400">
                                    {/* Timeline Node Point */}
                                    <div className="absolute -left-[17px] top-1.5 h-2 w-2 rounded-full bg-indigo-500 border border-slate-950 shadow-[0_0_8px_rgba(99,102,241,1)]"></div>
                                    <span className="font-semibold text-slate-300 block mb-0.5">Step {idx + 1}</span>
                                    <p className="leading-relaxed">{step}</p>
                                  </div>
                                ))}
                                {m.is_in_scope === false && (
                                  <div className="p-2.5 bg-rose-500/5 border border-rose-500/20 rounded-xl flex items-center gap-2 mt-2 text-rose-300/90 text-xs">
                                    <AlertTriangle className="h-4 w-4 text-rose-400 shrink-0" />
                                    <span>Query detected as outside legal domain. Guardrails restricted OpenSearch query injection.</span>
                                  </div>
                                )}
                              </div>
                            </details>
                          </div>
                        )}

                        {/* List retrieved sources */}
                        {m.sources && m.sources.length > 0 && (
                          <div className="border-t border-slate-800/80 pt-4 mt-4 space-y-2.5">
                            <span className="text-xs font-semibold text-slate-400 flex items-center gap-1.5">
                              <BookOpen className="h-3.5 w-3.5 text-indigo-400" />
                              CITED JUDICIAL PRECEDENTS ({m.sources.length})
                            </span>

                            <div className="grid grid-cols-1 sm:grid-cols-2 gap-2">
                              {m.sources.map((src, sIdx) => (
                                <div
                                  key={sIdx}
                                  onClick={() => setSelectedSource(src)}
                                  className="p-3 bg-slate-900/60 hover:bg-slate-900 border border-slate-800/60 hover:border-indigo-500/40 rounded-xl cursor-pointer transition-all flex flex-col justify-between text-left group"
                                >
                                  <div className="space-y-1">
                                    <div className="flex items-center justify-between gap-2">
                                      <span className="px-1.5 py-0.5 rounded-md text-[8px] font-bold bg-indigo-500/10 text-indigo-400 border border-indigo-500/20 truncate max-w-[120px]">
                                        {src.court || "Unknown Court"}
                                      </span>
                                      <span className="text-[9px] font-semibold text-emerald-400/90 bg-emerald-500/5 border border-emerald-500/15 px-1 py-0.5 rounded">
                                        Score {src.score}
                                      </span>
                                    </div>
                                    <h4 className="text-[11px] font-bold text-slate-200 line-clamp-1 group-hover:text-white transition-colors">
                                      {src.title}
                                    </h4>
                                    {src.section && (
                                      <p className="text-[9px] text-slate-500 font-medium truncate">
                                        Section: {src.section}
                                      </p>
                                    )}
                                  </div>
                                  <div className="flex items-center gap-1 text-[9px] text-indigo-400 font-bold mt-2 hover:text-indigo-300">
                                    <span>Inspect Citation</span>
                                    <ChevronRight className="h-3 w-3 transition-transform group-hover:translate-x-0.5" />
                                  </div>
                                </div>
                              ))}
                            </div>
                          </div>
                        )}
                      </div>
                    )}
                  </div>

                  {/* Feedback interface at bottom of response */}
                  {m.role === "assistant" && !m.loading && !m.content.startsWith("❌") && (
                    <div className="flex items-center justify-between w-full px-2 mt-0.5 text-xs text-slate-500">
                      <div className="flex items-center gap-2">
                        {m.trace_id && (
                          <span className="text-[9px] font-mono text-slate-600">
                            Trace: {m.trace_id.substring(0, 8)}...
                          </span>
                        )}
                      </div>

                      <div className="flex items-center gap-2.5">
                        {m.feedbackSubmitted ? (
                          <div className="flex items-center gap-1.5 bg-indigo-500/5 border border-indigo-500/20 px-2.5 py-1 rounded-full text-indigo-400 font-semibold text-[10px] animate-fade-in">
                            <Check className="h-3 w-3" />
                            <span>Recorded {m.feedbackScore === 1.0 ? "Helpful" : "Unhelpful"}</span>
                          </div>
                        ) : (
                          <>
                            <span className="text-[10px] font-medium text-slate-600">Evaluate response?</span>
                            <button
                              onClick={() => handleThumbsUp(m.id, m.trace_id || "")}
                              className="p-1 hover:bg-slate-900 rounded text-slate-500 hover:text-emerald-400 transition-colors"
                              title="Helpful Answer (Submit thumbs_up to Langfuse)"
                            >
                              <ThumbsUp className="h-3.5 w-3.5" />
                            </button>
                            <button
                              onClick={() => handleThumbsDownClick(m.id, m.trace_id || "")}
                              className="p-1 hover:bg-slate-900 rounded text-slate-500 hover:text-rose-400 transition-colors"
                              title="Unhelpful Answer (Submit thumbs_down to Langfuse)"
                            >
                              <ThumbsDown className="h-3.5 w-3.5" />
                            </button>
                          </>
                        )}
                      </div>
                    </div>
                  )}
                </div>
              ))}
            </div>
          )}
          <div ref={messagesEndRef} />
        </div>

        {/* BOTTOM USER INPUT AREA */}
        <div className="p-4 border-t border-slate-800/80 bg-slate-950/80 backdrop-blur-xl shrink-0 z-20">
          <div className="max-w-3xl mx-auto flex flex-col space-y-2">

            {/* Input wrap container with glowing ring */}
            <div className="relative rounded-2xl bg-slate-900/60 border border-slate-800 focus-within:border-indigo-500/50 focus-within:shadow-[0_0_20px_rgba(99,102,241,0.15)] transition-all flex items-end p-2 gap-2">

              <textarea
                ref={chatInputRef}
                rows={1}
                value={input}
                onChange={(e) => setInput(e.target.value)}
                onKeyDown={(e) => {
                  if (e.key === "Enter" && !e.shiftKey) {
                    e.preventDefault();
                    handleQuerySubmit(input);
                  }
                }}
                placeholder={
                  backendStatus === "offline"
                    ? "Warning: Gateway Offline. Enter legal query to execute..."
                    : "Ask a legal precedent question (e.g. doctrine of qualified immunity)..."
                }
                disabled={isStreaming}
                className="flex-1 max-h-40 min-h-[36px] py-1.5 px-3 bg-transparent text-slate-200 placeholder-slate-500 text-sm focus:outline-none resize-none disabled:opacity-50 disabled:cursor-not-allowed"
                style={{ height: "auto" }}
              />

              {isStreaming ? (
                <button
                  disabled
                  className="p-2.5 rounded-xl bg-slate-800 text-indigo-400 animate-pulse shrink-0"
                  title="Generating response..."
                >
                  <RefreshCw className="h-4.5 w-4.5 animate-spin" />
                </button>
              ) : (
                <button
                  onClick={() => handleQuerySubmit(input)}
                  disabled={!input.trim() || isStreaming}
                  className="p-2.5 rounded-xl bg-indigo-600 hover:bg-indigo-500 text-white shrink-0 shadow-lg shadow-indigo-600/30 hover:scale-[1.03] active:scale-[0.98] transition-all disabled:opacity-30 disabled:scale-100 disabled:shadow-none disabled:cursor-not-allowed"
                  title="Submit Question"
                >
                  <Send className="h-4.5 w-4.5" />
                </button>
              )}
            </div>

            {/* Micro disclaimer footer */}
            <div className="text-[10px] text-slate-600 text-center flex items-center justify-center gap-1 font-semibold">
              <span>Juris RAG uses LLMs to augment citation lookups. Standard RAG streams. Agentic RAG reasons.</span>
            </div>
          </div>
        </div>
      </main>

      {/* DETAILED PRECEDENT SLIDING DRAWER CITATIONS SIDE-BAR */}
      {selectedSource && (
        <div className="absolute inset-0 bg-slate-950/60 backdrop-blur-sm z-40 animate-fade-in flex justify-end">
          <div className="w-full max-w-lg h-full bg-slate-900 border-l border-slate-800 flex flex-col shadow-[0_0_50px_rgba(0,0,0,0.5)]">

            {/* Drawer Header */}
            <div className="h-16 border-b border-slate-800 flex items-center justify-between px-6 shrink-0 bg-slate-950/40">
              <div className="flex items-center gap-2">
                <FileText className="h-5 w-5 text-indigo-400" />
                <span className="font-bold text-slate-200">Judicial Record Citator</span>
              </div>
              <button
                onClick={() => setSelectedSource(null)}
                className="p-1.5 hover:bg-slate-800 rounded-lg text-slate-400 hover:text-white transition-colors"
                title="Close drawer"
              >
                <X className="h-4 w-4" />
              </button>
            </div>

            {/* Drawer Content */}
            <div className="flex-1 overflow-y-auto p-6 space-y-6">
              {/* Precedent Name */}
              <div className="space-y-1.5">
                <span className="text-[9px] font-bold text-indigo-400 tracking-widest uppercase">PRECEDENT TITLE</span>
                <h3 className="text-base font-bold text-white leading-relaxed">
                  {selectedSource.title}
                </h3>
              </div>

              {/* Jurisdiction Details Grid */}
              <div className="grid grid-cols-2 gap-4">
                <div className="bg-slate-950 p-3 rounded-xl border border-slate-800/80 space-y-0.5">
                  <span className="text-[9px] font-bold text-slate-500 block">JURISDICTION COURT</span>
                  <span className="text-xs font-semibold text-slate-300">{selectedSource.court || "Unknown"}</span>
                </div>
                <div className="bg-slate-950 p-3 rounded-xl border border-slate-800/80 space-y-0.5">
                  <span className="text-[9px] font-bold text-slate-500 block">RETRIEVAL MATCH</span>
                  <span className="text-xs font-semibold text-emerald-400">Score {selectedSource.score}</span>
                </div>
              </div>

              {/* Document Identity */}
              <div className="space-y-3 bg-slate-950 p-4 rounded-2xl border border-slate-850">
                <span className="text-[10px] font-bold text-slate-400 tracking-wider flex items-center gap-1.5">
                  <Database className="h-3.5 w-3.5 text-indigo-400" /> FILE IDENTIFICATION INDEX
                </span>

                <div className="space-y-2.5 text-xs">
                  <div className="flex justify-between border-b border-slate-900 pb-1.5 text-slate-400">
                    <span>Document ID</span>
                    <span className="font-mono text-slate-200">{selectedSource.document_id || "Unindexed"}</span>
                  </div>
                  {selectedSource.section && (
                    <div className="flex justify-between border-b border-slate-900 pb-1.5 text-slate-400">
                      <span>Section Reference</span>
                      <span className="font-semibold text-slate-200">{selectedSource.section}</span>
                    </div>
                  )}
                </div>
              </div>

              {/* Relevance Summary Details block */}
              <div className="space-y-2">
                <span className="text-[9px] font-bold text-indigo-400 tracking-widest uppercase">CONTEXTUAL ANALYSIS</span>
                <p className="text-xs text-slate-400 leading-relaxed bg-slate-950 p-3.5 rounded-xl border border-slate-800">
                  This record chunk was returned in response to dense semantic mapping queries. It represents highly relevant paragraphs in this legal action. Click below to download or inspect the complete external record.
                </p>
              </div>

              {/* Actions list */}
              {selectedSource.source_url && (
                <div className="pt-2">
                  <a
                    href={selectedSource.source_url}
                    target="_blank"
                    rel="noopener noreferrer"
                    className="w-full py-3 px-4 rounded-xl bg-indigo-600 hover:bg-indigo-500 text-white font-medium text-xs flex items-center justify-center gap-2 shadow-[0_0_15px_rgba(99,102,241,0.2)] transition-all hover:scale-[1.01]"
                  >
                    <ExternalLink className="h-4 w-4" />
                    <span>Open External Precedent Source Document</span>
                  </a>
                </div>
              )}
            </div>

            {/* Drawer Footer */}
            <div className="p-4 border-t border-slate-800 shrink-0 text-center bg-slate-950/20">
              <button
                onClick={() => setSelectedSource(null)}
                className="px-4 py-2 bg-slate-800 hover:bg-slate-700 text-slate-300 hover:text-white rounded-xl text-xs font-semibold transition-colors"
              >
                Close Citator Inspector
              </button>
            </div>

          </div>
        </div>
      )}

      {/* FEEDBACK COMMENT ACCORDION MODAL DIALOG */}
      {showFeedbackModal && (
        <div className="absolute inset-0 bg-slate-950/70 backdrop-blur-sm z-50 animate-fade-in flex items-center justify-center p-4">
          <div className="w-full max-w-md bg-slate-900 border border-slate-800 rounded-2xl overflow-hidden shadow-[0_0_50px_rgba(99,102,241,0.15)] flex flex-col">

            {/* Modal Header */}
            <div className="px-5 py-4 border-b border-slate-800 flex justify-between items-center bg-slate-950/40">
              <div className="flex items-center gap-2">
                <AlertTriangle className="h-4 w-4 text-indigo-400 animate-pulse" />
                <span className="font-bold text-slate-200">Evaluate Unhelpful Answer</span>
              </div>
              <button
                onClick={() => setShowFeedbackModal(false)}
                className="p-1 hover:bg-slate-800 rounded text-slate-400 hover:text-white"
              >
                <X className="h-4 w-4" />
              </button>
            </div>

            {/* Modal Body */}
            <div className="p-5 space-y-4 text-sm">
              <div className="space-y-1">
                <span className="text-xs font-bold text-slate-400 block">Why was this response unhelpful?</span>
                <p className="text-[11px] text-slate-500 leading-relaxed">
                  Your comments are pushed directly to Langfuse tracking instances. This helps improve index weighting and query rewriting engines.
                </p>
              </div>

              <textarea
                rows={4}
                value={feedbackComment}
                onChange={(e) => setFeedbackComment(e.target.value)}
                placeholder="Examples: The cited Supreme Court case is out of date, the RAG did not answer my specific exception, retrieval model hallucinated, etc..."
                className="w-full bg-slate-950 border border-slate-800 text-slate-200 p-3 rounded-xl focus:outline-none focus:ring-1 focus:ring-indigo-500 text-xs leading-relaxed placeholder-slate-600 resize-none"
              />
            </div>

            {/* Modal Footer */}
            <div className="px-5 py-3 border-t border-slate-800 flex justify-end gap-2 bg-slate-950/20 shrink-0">
              <button
                onClick={() => setShowFeedbackModal(false)}
                disabled={submittingFeedback}
                className="px-4 py-2 hover:bg-slate-800 text-slate-400 hover:text-white rounded-xl text-xs font-semibold transition-colors disabled:opacity-50"
              >
                Cancel
              </button>
              <button
                onClick={handleModalFeedbackSubmit}
                disabled={submittingFeedback}
                className="px-4 py-2 bg-indigo-600 hover:bg-indigo-500 text-white rounded-xl text-xs font-semibold transition-all flex items-center gap-1.5 disabled:opacity-50"
              >
                {submittingFeedback ? (
                  <>
                    <RefreshCw className="h-3.5 w-3.5 animate-spin" />
                    <span>Submitting...</span>
                  </>
                ) : (
                  <>
                    <Check className="h-3.5 w-3.5" />
                    <span>Submit Feedback</span>
                  </>
                )}
              </button>
            </div>

          </div>
        </div>
      )}

    </div>
  );
}
