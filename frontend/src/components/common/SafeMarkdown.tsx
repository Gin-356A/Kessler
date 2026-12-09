import type { ReactNode } from 'react';

const MAX_MARKDOWN_CHARS = 16000;

function isSafeHttpUrl(raw: string): boolean {
  try {
    const parsed = new URL(raw);
    return parsed.protocol === 'https:' || parsed.protocol === 'http:';
  } catch {
    return false;
  }
}

function renderInline(text: string, keyPrefix: string): ReactNode[] {
  const tokens: ReactNode[] = [];
  const pattern = /(\*\*[^*\n]+?\*\*|`[^`\n]+?`|\[[^\]\n]+?\]\([^)\s]+\))/g;
  let lastIdx = 0;
  let match: RegExpExecArray | null;
  let idx = 0;

  while ((match = pattern.exec(text)) !== null) {
    if (match.index > lastIdx) {
      tokens.push(text.slice(lastIdx, match.index));
    }
    const raw = match[0];
    const key = `${keyPrefix}-${idx++}`;
    if (raw.startsWith('**') && raw.endsWith('**')) {
      tokens.push(
        <strong key={key} className="font-semibold text-[#0B1220]">
          {raw.slice(2, -2)}
        </strong>,
      );
    } else if (raw.startsWith('`') && raw.endsWith('`')) {
      tokens.push(
        <code
          key={key}
          className="rounded bg-[#0B1220]/6 px-1 py-0.5 font-mono text-[0.9em] text-[#0B1220]"
        >
          {raw.slice(1, -1)}
        </code>,
      );
    } else if (raw.startsWith('[')) {
      const closeBracket = raw.indexOf('](');
      const label = raw.slice(1, closeBracket);
      const url = raw.slice(closeBracket + 2, -1);
      if (isSafeHttpUrl(url)) {
        tokens.push(
          <a
            key={key}
            href={url}
            target="_blank"
            rel="noopener noreferrer"
            className="underline text-[#2F4BC0] hover:text-[#1E3A8A]"
          >
            {label}
          </a>,
        );
      } else {
        tokens.push(label);
      }
    }
    lastIdx = match.index + raw.length;
  }

  if (lastIdx < text.length) {
    tokens.push(text.slice(lastIdx));
  }
  return tokens;
}

export function SafeMarkdown({
  content,
  className = '',
}: {
  content: string;
  className?: string;
}) {
  const bounded =
    content.length > MAX_MARKDOWN_CHARS
      ? `${content.slice(0, MAX_MARKDOWN_CHARS)}\n\n[Truncated for display]`
      : content;
  const lines = bounded.split(/\r?\n/);
  const blocks: ReactNode[] = [];
  let listItems: { key: string; content: string }[] = [];
  let orderedItems: { key: string; content: string }[] = [];

  const flushLists = (suffix: number) => {
    if (listItems.length > 0) {
      blocks.push(
        <ul key={`ul-${suffix}`} className="list-disc pl-5 space-y-1">
          {listItems.map((it) => (
            <li key={it.key}>{renderInline(it.content, it.key)}</li>
          ))}
        </ul>,
      );
      listItems = [];
    }
    if (orderedItems.length > 0) {
      blocks.push(
        <ol key={`ol-${suffix}`} className="list-decimal pl-5 space-y-1">
          {orderedItems.map((it) => (
            <li key={it.key}>{renderInline(it.content, it.key)}</li>
          ))}
        </ol>,
      );
      orderedItems = [];
    }
  };

  lines.forEach((rawLine, i) => {
    const trimmed = rawLine.trim();
    if (!trimmed) {
      flushLists(i);
      return;
    }
    if (/^---+$/.test(trimmed)) {
      flushLists(i);
      blocks.push(<hr key={`hr-${i}`} className="border-[#0B1220]/12 my-1.5" />);
      return;
    }
    const headingMatch = trimmed.match(/^(#{1,4})\s+(.+)$/);
    if (headingMatch && headingMatch[2]) {
      flushLists(i);
      blocks.push(
        <div key={`h-${i}`} className="font-semibold text-[#0B1220] pt-1">
          {renderInline(headingMatch[2], `h-${i}`)}
        </div>,
      );
      return;
    }
    const ulMatch = trimmed.match(/^[-*]\s+(.+)$/);
    if (ulMatch && ulMatch[1]) {
      if (orderedItems.length > 0) flushLists(i);
      listItems.push({ key: `li-${i}`, content: ulMatch[1] });
      return;
    }
    const olMatch = trimmed.match(/^\d+\.\s+(.+)$/);
    if (olMatch && olMatch[1]) {
      if (listItems.length > 0) flushLists(i);
      orderedItems.push({ key: `oli-${i}`, content: olMatch[1] });
      return;
    }
    flushLists(i);
    blocks.push(
      <p key={`p-${i}`} className="leading-relaxed">
        {renderInline(trimmed, `p-${i}`)}
      </p>,
    );
  });
  flushLists(lines.length);

  return <div className={`space-y-1.5 text-base leading-relaxed ${className}`}>{blocks}</div>;
}
