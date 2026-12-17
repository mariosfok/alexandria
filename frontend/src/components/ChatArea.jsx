import { useEffect, useRef, useState } from "react";
import { askQuestion } from "../api";
import MarkdownAnswer from "./MarkdownAnswer.jsx";

/**
 * Main chat panel where users ask questions about their indexed documents
 * and inspect grounded answers with expandable source citations.
 */
function ChatArea({ k, backendOnline, offlineError }) {
  const [messages, setMessages] = useState([]);
  const [input, setInput] = useState("");
  const [isLoading, setIsLoading] = useState(false);

  // Invisible anchor at the bottom of the message list so we can auto-scroll to new messages
  const bottomRef = useRef(null);

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages, isLoading]);

  async function handleSubmit(event) {
    // Prevent the browser from reloading the whole page when the form submits
    event.preventDefault();

    const trimmed = input.trim();
    if (!trimmed || isLoading || !backendOnline) return;

    // Include the last 6 non-error messages so follow-up questions keep context
    const recentHistory = messages
      .filter((msg) => !msg.isError && msg.content?.trim())
      .slice(-6)
      .map((msg) => ({ role: msg.role, content: msg.content }));

    // Immediately show the user's message in the chat history
    setMessages((prev) => [...prev, { role: "user", content: trimmed }]);
    setInput("");
    setIsLoading(true);

    try {
      const result = await askQuestion(trimmed, k, recentHistory);
      setMessages((prev) => [
        ...prev,
        {
          role: "assistant",
          content: result.answer,
          sources: result.sources || [],
          reasoning: result.reasoning || "",
          verified: Boolean(result.verified),
          verificationNotes: result.verification_notes || [],
          rewrittenQuery: result.rewritten_query || null,
        },
      ]);
    } catch (err) {
      setMessages((prev) => [
        ...prev,
        {
          role: "assistant",
          content: `Error: ${err.message}`,
          sources: [],
          isError: true,
        },
      ]);
    } finally {
      setIsLoading(false);
    }
  }

  function handleClearChat() {
    setMessages([]);
  }

  return (
    <main className="chat-panel">
      <div className="chat-header">
        <div>
          <h2>Ask Alexandria</h2>
          <p className="muted-text">
            Answers grounded in your personal library (EN &amp; GR)
          </p>
        </div>

        {messages.length > 0 && (
          <button
            type="button"
            className="secondary-btn"
            onClick={handleClearChat}
            disabled={isLoading}
          >
            Clear chat
          </button>
        )}
      </div>

      {!backendOnline && offlineError && (
        <p className="error-hint">
          Could not reach FastAPI at <code>http://localhost:8000</code> (
          {offlineError}). Start it with:{" "}
          <code>uvicorn src.api.server:app --reload</code>
        </p>
      )}

      <div className="chat-messages">
        {messages.length === 0 ? (
          <div className="empty-chat">
            <div className="empty-card">
              <div className="empty-icon" aria-hidden="true">
                <svg
                  width="28"
                  height="28"
                  viewBox="0 0 24 24"
                  fill="none"
                  stroke="currentColor"
                  strokeWidth="1.6"
                  strokeLinecap="round"
                  strokeLinejoin="round"
                >
                  <path d="M4 19.5A2.5 2.5 0 0 1 6.5 17H20" />
                  <path d="M6.5 2H20v20H6.5A2.5 2.5 0 0 1 4 19.5v-15A2.5 2.5 0 0 1 6.5 2z" />
                  <line x1="8.5" y1="7" x2="16" y2="7" />
                  <line x1="8.5" y1="11" x2="14" y2="11" />
                </svg>
              </div>
              <h3>Your library is ready</h3>
              <p className="muted-text">
                Upload TXT or PDF notes in the sidebar, then ask a question
                below in English or Greek.
              </p>
            </div>
          </div>
        ) : (
          messages.map((msg, index) => (
            <div
              key={index}
              className={`message-bubble message-${msg.role} ${
                msg.isError ? "message-error" : ""
              }`}
            >
              <div className="message-header-row">
                <span className="message-role">
                  {msg.role === "user" ? "You" : "Alexandria"}
                </span>

                {msg.role === "assistant" && !msg.isError && msg.verified && (
                  <span className="verify-badge verify-ok">Verified</span>
                )}
                {msg.role === "assistant" &&
                  !msg.isError &&
                  !msg.verified &&
                  msg.verificationNotes?.length > 0 && (
                    <span className="verify-badge verify-revised">Revised</span>
                  )}
              </div>
              {msg.role === "assistant" && !msg.isError ? (
                <div className="message-content markdown-body">
                  <MarkdownAnswer content={msg.content} />
                </div>
              ) : (
                <div className="message-content">{msg.content}</div>
              )}

              {msg.role === "assistant" &&
                !msg.isError &&
                (msg.reasoning ||
                  msg.rewrittenQuery ||
                  msg.verificationNotes?.length > 0) && (
                  <details className="reasoning-box">
                    <summary>
                      <span>Reasoning &amp; Self-Check</span>
                    </summary>
                    <div className="reasoning-body">
                      {msg.rewrittenQuery && (
                        <p>
                          <span className="reasoning-label">Search refined:</span>{" "}
                          &ldquo;{msg.rewrittenQuery}&rdquo;
                        </p>
                      )}
                      {msg.reasoning && (
                        <p>
                          <span className="reasoning-label">Reasoning:</span>{" "}
                          {msg.reasoning}
                        </p>
                      )}
                      <div>
                        <span className="reasoning-label">Self-Check:</span>{" "}
                        {msg.verified && msg.verificationNotes?.length === 0 ? (
                          <span>
                            Passed &mdash; all claims matched the retrieved sources.
                          </span>
                        ) : (
                          <ul className="reasoning-notes">
                            {msg.verificationNotes.map((note, noteIdx) => (
                              <li key={noteIdx}>{note}</li>
                            ))}
                          </ul>
                        )}
                      </div>
                    </div>
                  </details>
                )}

              {msg.sources && msg.sources.length > 0 && (
                <details className="sources-box">
                  <summary>
                    <span>Sources</span>
                    <span className="sources-count">{msg.sources.length}</span>
                  </summary>
                  <ul className="sources-list">
                    {msg.sources.map((item, srcIdx) => (
                      <li
                        key={`${item.source}-${item.page}-${srcIdx}`}
                        className="source-row"
                      >
                        <span className="source-name">{item.source}</span>
                        <span className="source-page">p. {item.page}</span>
                      </li>
                    ))}
                  </ul>
                </details>
              )}
            </div>
          ))
        )}

        {isLoading && (
          <div className="message-bubble message-assistant loading-bubble">
            <div className="message-role">Alexandria</div>
            <div className="loading-indicator">
              <span className="typing-dots" aria-hidden="true">
                <i />
                <i />
                <i />
              </span>
              <span>Searching, reasoning &amp; verifying...</span>
            </div>
          </div>
        )}

        <div ref={bottomRef} />
      </div>

      <form className="chat-form" onSubmit={handleSubmit}>
        <input
          type="text"
          className="chat-input"
          placeholder="Ask a question about your documents..."
          value={input}
          onChange={(event) => setInput(event.target.value)}
          disabled={!backendOnline || isLoading}
        />
        <button
          type="submit"
          className="primary-btn send-btn"
          disabled={!backendOnline || isLoading || !input.trim()}
        >
          {isLoading ? "Thinking..." : "Send"}
        </button>
      </form>
    </main>
  );
}

export default ChatArea;
