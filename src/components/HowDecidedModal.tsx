import { X } from 'lucide-react';
import { RUBRIC_DIMENSIONS, SCORING_WEIGHTS } from '../scoring';

interface HowDecidedModalProps {
  open: boolean;
  onClose: () => void;
}

export function HowDecidedModal({ open, onClose }: HowDecidedModalProps) {
  if (!open) return null;

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center bg-slate-900/45 p-4"
      role="dialog"
      aria-modal="true"
      aria-labelledby="how-decided-title"
    >
      <div className="max-h-[88vh] w-full max-w-3xl overflow-y-auto rounded-xl border border-slate-200 bg-white p-6 shadow-xl">
        <div className="flex items-start justify-between gap-4 border-b border-slate-200 pb-4">
          <div>
            <h2 id="how-decided-title" className="text-xl font-bold text-slate-900">
              How was this decided?
            </h2>
            <p className="mt-1 text-sm text-slate-600">
              Technical breakdown of the local audio and scoring pipeline. Everything runs on your CPU with no cloud uploads.
            </p>
          </div>
          <button
            type="button"
            onClick={onClose}
            className="rounded-lg border border-slate-200 p-2 text-slate-600 hover:bg-slate-100 hover:text-slate-900"
            aria-label="Close technical details"
          >
            <X className="h-5 w-5" />
          </button>
        </div>

        <div className="mt-5 space-y-6 text-sm text-slate-700">
          <section>
            <h3 className="text-base font-semibold text-slate-900">1. Speech to text (Whisper small, int8 CPU)</h3>
            <p className="mt-1">
              Audio is transcribed locally using <span className="font-mono-tabular">faster-whisper</span> (<span className="font-mono-tabular">small</span>, <span className="font-mono-tabular">int8</span>) with Silero VAD silence filtering and your session vocabulary prompt. Quiet gaps of 1.5 s or longer that still contain acoustic energy (12 dB above the 10th-percentile noise floor in at least 25% of frames) are re-transcribed without VAD and marked <strong>recovered</strong>. Stock end-of-file phrases (such as &ldquo;Thank you for watching&rdquo;) starting in the last 3 seconds are removed and logged.
            </p>
          </section>

          <section>
            <h3 className="text-base font-semibold text-slate-900">2. Who is speaking (ECAPA-TDNN voice embeddings)</h3>
            <p className="mt-1">
              Each enrolled speaker clip produces a normalised voice vector using SpeechBrain (<span className="font-mono-tabular">spkrec-ecapa-voxceleb</span>). A 1.5 s window slides every 0.5 s across the recording, comparing cosine similarity to every enrolled voice. Each word gets the distance-weighted average (<span className="font-mono-tabular">weight = 1 / (0.2 + distance)</span>), runs under 0.5 s are merged into the better-fitting neighbour, and utterances with mean similarity below 0.25 or margin below 0.05 are flagged <strong>low confidence</strong>. Teacher (<span className="font-mono-tabular">T</span>) lines provide context only and are never scored.
            </p>
          </section>

          <section>
            <h3 className="text-base font-semibold text-slate-900">3. Contribution analysis &amp; rules</h3>
            <p className="mt-1">
              Sentence meaning is represented with <span className="font-mono-tabular">all-MiniLM-L6-v2</span> embeddings (normalised), combined with topic cosine similarity (&ldquo;how related to the topic&rdquo;), course cosine similarity, and text cues. Models trained once on <span className="font-mono-tabular">synthetic_utterances.csv</span> predict form, category (1–7), and quality <span className="font-mono-tabular">Q</span> (0–5). Post-model gates enforce:
            </p>
            <ul className="mt-2 list-disc space-y-1 pl-5">
              <li>Unclear repetition loops (5+ repeated words) or no real words &rarr; Category 8, no score, sent for teacher review.</li>
              <li>Similarity &ge; 0.85 to the previous line (without a question mark) &rarr; <span className="font-mono-tabular">REPEAT</span>, Category 6, <span className="font-mono-tabular">Q = 0</span>.</li>
              <li>Bare agreement (<span className="font-mono-tabular">AGREE</span>) &rarr; Category 6, <span className="font-mono-tabular">Q = 0</span>.</li>
              <li>Category 7 (unrelated) &rarr; <span className="font-mono-tabular">Q = 0</span>; Category 6 (superficial) &rarr; <span className="font-mono-tabular">Q</span> capped at 1.5.</li>
            </ul>
          </section>

          <section>
            <h3 className="text-base font-semibold text-slate-900">4. Six-dimension framework &amp; exact formula (Teacher Rating Mode)</h3>
            <p className="mt-1">
              When you use <strong>Rate it yourself</strong>, your 0–5 ratings on the six dimensions compute:
            </p>
            <div className="mt-2 rounded-lg border border-slate-200 bg-slate-50 p-3 font-mono-tabular text-xs text-slate-900">
              <div>D_eff = min(D, C + 1)</div>
              <div>V = max(CT, E, A) if C &ge; 3 else 0</div>
              <div>
                Q = 5 &times; ({SCORING_WEIGHTS.R.toFixed(2)}&times;(R/5) + {SCORING_WEIGHTS.C.toFixed(2)}&times;(C/5) +{' '}
                {SCORING_WEIGHTS.D_eff.toFixed(2)}&times;(D_eff/5) + {SCORING_WEIGHTS.V.toFixed(2)}&times;(V/5))
              </div>
              <div className="mt-1 text-slate-600">
                Student suggested score (0–10) = 2 &times; mean(Q over scored utterances, zeros included, Category 8 excluded)
              </div>
            </div>
            <div className="mt-3 grid grid-cols-1 gap-2 sm:grid-cols-2">
              {RUBRIC_DIMENSIONS.map((d) => (
                <div key={d.key} className="rounded-lg border border-slate-200 p-2.5">
                  <div className="font-semibold text-slate-900">
                    {d.key}: {d.name}
                  </div>
                  <div className="text-xs text-slate-600">{d.question}</div>
                </div>
              ))}
            </div>
          </section>
        </div>

        <div className="mt-6 flex justify-end border-t border-slate-200 pt-4">
          <button
            type="button"
            onClick={onClose}
            className="rounded-lg bg-slate-900 px-4 py-2 text-sm font-semibold text-white hover:bg-slate-800"
          >
            Close
          </button>
        </div>
      </div>
    </div>
  );
}
