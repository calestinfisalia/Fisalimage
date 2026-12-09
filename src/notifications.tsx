import { useLayoutEffect, useState } from "react";

export type NotificationKind = "success" | "error" | "info";

interface NotificationMessage {
  id: string;
  kind: NotificationKind;
  message: string;
}

const notificationEvent = "fisalia:notification";
const recentNotifications = new Map<string, number>();

export function notify(message: string, kind: NotificationKind = "info") {
  if (!message.trim() || typeof window === "undefined") return;
  const now = Date.now();
  const dedupeKey = `${kind}:${message}`;
  const lastSent = recentNotifications.get(dedupeKey);
  if (lastSent !== undefined && now - lastSent < 1200) return;
  recentNotifications.set(dedupeKey, now);
  for (const [key, timestamp] of recentNotifications) {
    if (now - timestamp > 10000) recentNotifications.delete(key);
  }
  const id = `${Date.now()}-${Math.random().toString(36).slice(2)}`;
  window.dispatchEvent(
    new CustomEvent<NotificationMessage>(notificationEvent, {
      detail: { id, kind, message },
    }),
  );
}

export function NotificationViewport() {
  const [messages, setMessages] = useState<NotificationMessage[]>([]);

  useLayoutEffect(() => {
    const timers = new Map<string, number>();
    const removeMessage = (id: string) => {
      const timer = timers.get(id);
      if (timer !== undefined) window.clearTimeout(timer);
      timers.delete(id);
      setMessages((current) => current.filter((message) => message.id !== id));
    };
    const receiveMessage = (event: Event) => {
      const message = (event as CustomEvent<NotificationMessage>).detail;
      if (!message?.id || !message.message) return;
      setMessages((current) => [...current.slice(-3), message]);
      timers.set(
        message.id,
        window.setTimeout(
          () => removeMessage(message.id),
          message.kind === "error" ? 7000 : 4500,
        ),
      );
    };

    window.addEventListener(notificationEvent, receiveMessage);
    return () => {
      window.removeEventListener(notificationEvent, receiveMessage);
      for (const timer of timers.values()) window.clearTimeout(timer);
    };
  }, []);

  return (
    <div aria-live="polite" className="notification-viewport">
      {messages.map((message) => (
        <div
          className={`notification-toast ${message.kind}`}
          key={message.id}
          role={message.kind === "error" ? "alert" : "status"}
        >
          <span className="notification-toast-mark" aria-hidden="true">
            {message.kind === "success" ? "✓" : message.kind === "error" ? "!" : "i"}
          </span>
          <span className="notification-toast-message">{message.message}</span>
          <button
            aria-label="Dismiss notification"
            onClick={() => {
              setMessages((current) => current.filter((item) => item.id !== message.id));
            }}
            type="button"
          >
            ×
          </button>
        </div>
      ))}
    </div>
  );
}
