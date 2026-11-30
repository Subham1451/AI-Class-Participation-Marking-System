export function getSpeakerClasses(speakerId: string): {
  chip: string;
  dot: string;
  label: string;
} {
  const spk = speakerId.toUpperCase();
  if (spk === 'T') {
    return {
      chip: 'bg-slate-900 text-white border-slate-900',
      dot: 'bg-slate-900',
      label: 'T · Teacher',
    };
  }
  const palette: Record<string, { chip: string; dot: string }> = {
    S01: { chip: 'bg-blue-50 text-blue-900 border-blue-300', dot: 'bg-blue-600' },
    S02: { chip: 'bg-emerald-50 text-emerald-900 border-emerald-300', dot: 'bg-emerald-600' },
    S03: { chip: 'bg-amber-50 text-amber-900 border-amber-300', dot: 'bg-amber-600' },
    S04: { chip: 'bg-indigo-50 text-indigo-900 border-indigo-300', dot: 'bg-indigo-600' },
    S05: { chip: 'bg-rose-50 text-rose-900 border-rose-300', dot: 'bg-rose-600' },
    S06: { chip: 'bg-cyan-50 text-cyan-900 border-cyan-300', dot: 'bg-cyan-600' },
  };
  const match = palette[spk] ?? {
    chip: 'bg-slate-100 text-slate-900 border-slate-300',
    dot: 'bg-slate-600',
  };
  return { ...match, label: spk };
}

export function formatTime(seconds: number): string {
  const s = Math.max(0, Math.floor(seconds));
  const m = Math.floor(s / 60);
  const rem = s % 60;
  return `${m}:${String(rem).padStart(2, '0')}`;
}

export function getCategoryStyle(cat: number): string {
  switch (cat) {
    case 0:
      return 'text-slate-600 bg-slate-100 border-slate-200';
    case 1:
    case 4:
    case 5:
      return 'text-emerald-900 bg-emerald-50 border-emerald-300';
    case 2:
    case 3:
      return 'text-blue-900 bg-blue-50 border-blue-300';
    case 6:
      return 'text-amber-900 bg-amber-50 border-amber-300';
    case 7:
      return 'text-rose-900 bg-rose-50 border-rose-300';
    case 8:
      return 'text-slate-900 bg-slate-200 border-slate-400';
    default:
      return 'text-slate-800 bg-slate-100 border-slate-300';
  }
}
