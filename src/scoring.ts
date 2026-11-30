import type { ManualRatings, RubricDimension } from './types';

export const CATEGORY_NAMES: Record<number, string> = {
  1: 'High-value contribution',
  2: 'Relevant contribution',
  3: 'Clarification question',
  4: 'Extension',
  5: 'Critical contribution',
  6: 'Superficial contribution',
  7: 'Unrelated contribution',
  8: 'Insufficient evidence (needs review)',
};

export const SCORING_WEIGHTS = {
  R: 0.20,
  C: 0.25,
  D_eff: 0.25,
  V: 0.30,
} as const;

export const RUBRIC_DIMENSIONS: RubricDimension[] = [
  {
    key: 'R',
    name: 'Relevance',
    question: 'Is it about what the class is discussing now (or a concept explicitly linked to it)?',
    anchors: {
      0: 'No connection to the course',
      1: 'Course-level theme only, not the current concept',
      2: 'Loosely connected, or only a reaction ("Yes sir")',
      3: 'On topic but general',
      4: 'Directly about the current concept',
      5: 'Addresses the exact point or question raised',
    },
  },
  {
    key: 'C',
    name: 'Correctness',
    question: 'Is the content correct? (For a question: is the premise sound?)',
    anchors: {
      0: 'Clearly wrong',
      1: 'Mostly wrong (major misconception)',
      2: 'Partly wrong (contains a misconception)',
      3: 'Acceptable but trivial, or nothing incorrect said (default for agreement)',
      4: 'Correct',
      5: 'Correct and precise',
    },
  },
  {
    key: 'D',
    name: 'Depth',
    question: 'How much conceptual substance? (D can never exceed C + 1)',
    anchors: {
      0: 'None',
      1: 'A fragment or keyword',
      2: 'Correct but basic',
      3: 'Adds a reason or detail',
      4: 'Explains a mechanism or gives a reasoned argument',
      5: 'Complete, precise reasoning',
    },
  },
  {
    key: 'CT',
    name: 'Critical thinking',
    question: 'Does it challenge, compare or evaluate an idea with a reason?',
    anchors: {
      0: 'Absent',
      1: 'Very slight questioning',
      2: 'Slight comparison or evaluation',
      3: 'Clearly present',
      4: 'Strong critical evaluation',
      5: 'Rigorous challenge or comparison with clear reasoning',
    },
  },
  {
    key: 'E',
    name: 'Extension',
    question: 'Does it link two concepts, explain why or how, build on someone, or (for a question) move the discussion forward?',
    anchors: {
      0: 'Absent',
      1: 'Very slight link',
      2: 'Slight elaboration',
      3: 'Clearly present',
      4: 'Strong connection or forward-moving question',
      5: 'Deep synthesis linking concepts or building on peers',
    },
  },
  {
    key: 'A',
    name: 'Application',
    question: 'Does it give an example or apply the concept to a real situation?',
    anchors: {
      0: 'Absent',
      1: 'Very slight hint of an example',
      2: 'Slight or generic example',
      3: 'Clearly present',
      4: 'Strong real-world application',
      5: 'Specific, correct, real-world application',
    },
  },
];

export function computeManualRating(params: {
  R: number;
  C: number;
  D: number;
  CT: number;
  E: number;
  A: number;
  form?: string;
  is_unclear?: boolean;
  is_repeat?: boolean;
  is_bare_agreement?: boolean;
  is_elaboration_new?: boolean;
}): ManualRatings {
  const clamp = (n: number) => Math.max(0, Math.min(5, n));
  const R = clamp(params.R);
  const C = clamp(params.C);
  const D = clamp(params.D);
  const CT = clamp(params.CT);
  const E = clamp(params.E);
  const A = clamp(params.A);
  const form = params.form ?? 'ANSWER';

  const dEff = Math.min(D, C + 1);
  const v = C >= 3 ? Math.max(CT, E, A) : 0;

  const qRaw =
    5.0 *
    (SCORING_WEIGHTS.R * (R / 5) +
      SCORING_WEIGHTS.C * (C / 5) +
      SCORING_WEIGHTS.D_eff * (dEff / 5) +
      SCORING_WEIGHTS.V * (v / 5));

  if (params.is_unclear) {
    return {
      R,
      C,
      D,
      D_eff: Number(dEff.toFixed(2)),
      CT,
      E,
      A,
      V: Number(v.toFixed(2)),
      Q: null,
      category: 8,
      category_name: CATEGORY_NAMES[8],
      flags: ['needs_review'],
      rules_fired: ['Evidence unclear -> Category 8 (no score, sent for review)'],
    };
  }

  const rulesFired: string[] = [];
  const flags: string[] = [];
  let qFinal = qRaw;

  if (params.is_repeat) {
    qFinal = 0;
    rulesFired.push('Repeat of previous line -> Q = 0');
  } else if (params.is_bare_agreement || form === 'AGREE') {
    qFinal = 0;
    rulesFired.push('Bare agreement -> Q = 0');
  } else if (R === 0) {
    qFinal = 0;
    rulesFired.push('Relevance R = 0 -> Q = 0');
  } else if (R === 1) {
    if (qFinal > 1.5) {
      rulesFired.push('Relevance R = 1 -> Q capped at 1.5');
    }
    qFinal = Math.min(qFinal, 1.5);
  }

  qFinal = Number(Math.max(0, Math.min(5, qFinal)).toFixed(2));

  let cat = 6;
  if (R === 0) {
    cat = 7;
  } else if (params.is_repeat || params.is_bare_agreement || form === 'AGREE') {
    cat = 6;
  } else if (form === 'CHALLENGE' && CT >= 3) {
    cat = 5;
  } else if (form === 'QUESTION' && R >= 2) {
    cat = 3;
  } else if ((form === 'ELABORATE' || params.is_elaboration_new) && params.is_elaboration_new) {
    cat = 4;
  } else if (qFinal >= 3.5 && v >= 3) {
    cat = 1;
  } else if (R >= 3 && C >= 3 && qFinal >= 1.5) {
    cat = 2;
  } else {
    cat = 6;
    if (R >= 3 && C < 3) {
      flags.push('misconception');
      rulesFired.push('R >= 3 and C < 3 -> flagged as misconception');
    }
  }

  if (C < 3 && Math.max(CT, E, A) > 0) {
    rulesFired.push('C < 3 -> value-add V = 0');
  }

  return {
    R,
    C,
    D,
    D_eff: Number(dEff.toFixed(2)),
    CT,
    E,
    A,
    V: Number(v.toFixed(2)),
    Q: qFinal,
    category: cat,
    category_name: CATEGORY_NAMES[cat],
    flags,
    rules_fired: rulesFired,
  };
}
