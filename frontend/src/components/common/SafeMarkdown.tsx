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
  const pattern = /(\*\*[^*\n]+?\*\*|\*[^*\n]+?\*|`[^`\n]+?`|\[[^\]\n]+?\]\([^)\n]+\))/g;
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
          {renderInline(raw.slice(2, -2), `${key}-b`)}
        </strong>,
      );
    } else if (raw.startsWith('*') && raw.endsWith('*') && raw.length > 2) {
      tokens.push(
        <em key={key} className="italic">
          {renderInline(raw.slice(1, -1), `${key}-i`)}
        </em>,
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

function parsePipeRow(line: string): string[] {
  const trimmed = line.trim().replace(/^\|/, '').replace(/\|$/, '');
  return trimmed.split('|').map((c) => c.trim());
}

function isSeparatorRow(line: string): boolean {
  const cells = parsePipeRow(line);
  return cells.length > 0 && cells.every((c) => /^:?-{2,}:?$/.test(c));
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
  let quoteLines: string[] = [];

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
    if (quoteLines.length > 0) {
      blocks.push(
        <blockquote
          key={`bq-${suffix}`}
          className="border-l-2 border-l-[#2F4BC0]/45 bg-[#0B1220]/[0.03] pl-3 py-1.5 text-sm text-[#3B4558] rounded-r"
        >
          {quoteLines.map((ql, qi) => (
            <p key={`bqp-${suffix}-${qi}`}>{renderInline(ql, `bq-${suffix}-${qi}`)}</p>
          ))}
        </blockquote>,
      );
      quoteLines = [];
    }
  };

  for (let i = 0; i < lines.length; i += 1) {
    const trimmed = (lines[i] ?? '').trim();
    if (!trimmed) {
      flushLists(i);
      continue;
    }

    // Pipe table block
    const nextLine = (lines[i + 1] ?? '').trim();
    if (trimmed.includes('|') && nextLine.includes('|') && isSeparatorRow(nextLine)) {
      flushLists(i);
      const headers = parsePipeRow(trimmed);
      const rows: string[][] = [];
      let j = i + 2;
      while (j < lines.length) {
        const rowRaw = (lines[j] ?? '').trim();
        if (!rowRaw || !rowRaw.includes('|')) break;
        rows.push(parsePipeRow(rowRaw));
        j += 1;
      }
      blocks.push(
        <div key={`tbl-${i}`} className="overflow-x-auto rounded-lg border border-[#0B1220]/14 my-1.5">
          <table className="w-full border-collapse text-left text-sm">
            <thead className="bg-[#0B1220]/[0.04] text-[#0B1220]">
              <tr>
                {headers.map((h, hi) => (
                  <th key={`th-${i}-${hi}`} className="px-3 py-2 font-semibold border-b border-[#0B1220]/12">
                    {renderInline(h, `th-${i}-${hi}`)}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody className="divide-y divide-[#0B1220]/10">
              {rows.map((r, ri) => (
                <tr key={`tr-${i}-${ri}`} className="bg-white/60">
                  {headers.map((_, ci) => (
                    <td key={`td-${i}-${ri}-${ci}`} className="px-3 py-1.5 text-[#3B4558] tabular-nums">
                      {renderInline(r[ci] ?? '', `td-${i}-${ri}-${ci}`)}
                    </td>
                  ))}
                </tr>
              ))}
            </tbody>
          </table>
        </div>,
      );
      i = j - 1;
      continue;
    }

    if (/^---+$/.test(trimmed)) {
      flushLists(i);
      blocks.push(<hr key={`hr-${i}`} className="border-[#0B1220]/12 my-1.5" />);
      continue;
    }

    const bqMatch = trimmed.match(/^>\s?(.*)$/);
    if (bqMatch) {
      if (listItems.length > 0 || orderedItems.length > 0) flushLists(i);
      quoteLines.push(bqMatch[1] ?? '');
      continue;
    }

    const headingMatch = trimmed.match(/^(#{1,4})\s+(.+)$/);
    if (headingMatch && headingMatch[2]) {
      flushLists(i);
      blocks.push(
        <div key={`h-${i}`} className="font-semibold text-[#0B1220] pt-1">
          {renderInline(headingMatch[2], `h-${i}`)}
        </div>,
      );
      continue;
    }

    const ulMatch = trimmed.match(/^[-*]\s+(.+)$/);
    if (ulMatch && ulMatch[1]) {
      if (orderedItems.length > 0 || quoteLines.length > 0) flushLists(i);
      listItems.push({ key: `li-${i}`, content: ulMatch[1] });
      continue;
    }

    const olMatch = trimmed.match(/^\d+\.\s+(.+)$/);
    if (olMatch && olMatch[1]) {
      if (listItems.length > 0 || quoteLines.length > 0) flushLists(i);
      orderedItems.push({ key: `oli-${i}`, content: olMatch[1] });
      continue;
    }

    flushLists(i);
    blocks.push(
      <p key={`p-${i}`} className="leading-relaxed">
        {renderInline(trimmed, `p-${i}`)}
      </p>,
    );
  }
  flushLists(lines.length);

  return <div className={`space-y-1.5 text-base leading-relaxed ${className}`}>{blocks}</div>;
}
