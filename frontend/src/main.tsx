import React, { useState } from 'react';
import ReactDOM from 'react-dom/client';
import App from './App';
import './style.css';

interface Revision {
  hash: string;
  subject: string;
}

const revisionsUrl = '/__resonance_revisions__/';

function CanvasRevisionPreview() {
  const [open, setOpen] = useState(false);
  const [revisions, setRevisions] = useState<Revision[]>([]);
  const [index, setIndex] = useState(0);
  const [status, setStatus] = useState('');
  const active = revisions[index - 1];

  async function toggle() {
    if (open) {
      setOpen(false);
      setIndex(0);
      return;
    }

    setOpen(true);
    if (revisions.length) return;
    setStatus('Loading revisions…');
    try {
      const response = await fetch(`${revisionsUrl}list`);
      if (!response.ok) throw new Error('Revision list unavailable');
      setRevisions(await response.json() as Revision[]);
      setStatus('');
    } catch {
      setStatus('Could not load revisions. Close and reopen to retry.');
    }
  }

  return (
    <>
      {active ? (
        <iframe
          key={active.hash}
          className="canvas-revision-frame"
          title={`Canvas at ${active.hash}`}
          src={`${revisionsUrl}${active.hash}/`}
        />
      ) : <App />}
      <div className="canvas-revision-controls">
        <button type="button" aria-expanded={open} onClick={() => void toggle()}>Revisions</button>
        {open && (
          <div className="canvas-revision-panel">
            <button type="button" aria-label="Previous revision" disabled={index === 0} onClick={() => setIndex(index - 1)}>‹</button>
            <select aria-label="Canvas revision" value={index} onChange={(event) => setIndex(Number(event.target.value))}>
              <option value={0}>Working version</option>
              {revisions.map(({ hash, subject }, position) => (
                <option key={hash} value={position + 1}>{hash} · {subject}</option>
              ))}
            </select>
            <button type="button" aria-label="Next revision" disabled={index === revisions.length} onClick={() => setIndex(index + 1)}>›</button>
            {status && <div role="status">{status}</div>}
          </div>
        )}
      </div>
    </>
  );
}

ReactDOM.createRoot(document.getElementById('root')!).render(
  <React.StrictMode>{import.meta.env.DEV ? <CanvasRevisionPreview /> : <App />}</React.StrictMode>,
);
