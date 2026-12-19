import { motion } from "framer-motion";
import {
  ArrowRight,
  Cpu,
  Database,
  Globe2,
  Layers,
  ShieldCheck,
  Sparkles,
  Zap,
} from "lucide-react";
import { Link } from "react-router-dom";
import type { HealthResponse } from "../types/api";
import { StatusBadge } from "../components/StatusBadge";

interface HomePageProps {
  health: HealthResponse | null;
  healthError: string | null;
}

const FEATURES = [
  {
    icon: Layers,
    title: "Custom PyTorch Transformer",
    desc: "Built from scratch with sinusoidal positional encoding, multi-head self/cross-attention, Pre-LN blocks, and padding/causal masks.",
  },
  {
    icon: Zap,
    title: "Greedy & Beam Decoding",
    desc: "Switch between fast greedy decoding and length-normalized beam search decoding directly from the Transliteration Studio.",
  },
  {
    icon: Database,
    title: "AI4Bharat Aksharantar",
    desc: "Automated download, archive inspection, Unicode NFC normalization, deduplication, and strict train/val/test leakage prevention.",
  },
  {
    icon: ShieldCheck,
    title: "Zero Fake Fallbacks",
    desc: "No hardcoded dictionaries, no rule-based hacks, no external APIs. Honest status indicators when model artifacts are awaiting training.",
  },
];

const PIPELINE_STEPS = [
  {
    step: "01",
    title: "Character Tokenization",
    desc: "Normalizes Romanized input with Unicode NFC and encodes characters into integer IDs with PAD, SOS, EOS, and UNK tokens.",
  },
  {
    step: "02",
    title: "Transformer Encoder",
    desc: "Multi-head self-attention layers build rich contextual representations across every Romanized character.",
  },
  {
    step: "03",
    title: "Autoregressive Decoder",
    desc: "Masked self-attention and encoder–decoder cross-attention emit Tamil Unicode characters one step at a time.",
  },
];

const PLANNED_LANGS = [
  { name: "Tamil", native: "தமிழ்", code: "ta" },
  { name: "Hindi", native: "हिन्दी", code: "hi" },
  { name: "Telugu", native: "తెలుగు", code: "te" },
  { name: "Malayalam", native: "മലയാളം", code: "ml" },
  { name: "Kannada", native: "ಕನ್ನಡ", code: "kn" },
  { name: "Bengali", native: "বাংলা", code: "bn" },
  { name: "Gujarati", native: "ગુજરાતી", code: "gu" },
  { name: "Marathi", native: "मराठी", code: "mr" },
  { name: "Punjabi", native: "ਪੰਜਾਬੀ", code: "pa" },
];

export function HomePage({ health }: HomePageProps) {
  return (
    <div className="space-y-20 py-12">
      {/* Hero */}
      <section className="mx-auto max-w-6xl px-4 sm:px-6">
        <motion.div
          initial={{ opacity: 0, y: 16 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ duration: 0.45 }}
          className="mx-auto max-w-3xl text-center"
        >
          <div className="mb-6 inline-flex items-center gap-2 rounded-full border border-violet-200 bg-violet-50 px-3.5 py-1 text-xs font-medium text-violet-700 dark:border-violet-800/60 dark:bg-violet-950/50 dark:text-violet-300">
            <Sparkles className="h-3.5 w-3.5" />
            Custom Encoder–Decoder Transformer • PyTorch + FastAPI
          </div>

          <h1 className="text-4xl font-extrabold tracking-tight text-slate-900 sm:text-6xl dark:text-white">
            Neural Transliteration for{" "}
            <span className="gradient-text">Indian Languages</span>
          </h1>

          <p className="mt-6 text-lg leading-relaxed text-slate-600 dark:text-slate-300">
            Convert Romanized text into native Indic scripts while preserving
            pronunciation — powered exclusively by our custom character-level
            Encoder–Decoder Transformer trained on AI4Bharat Aksharantar.
          </p>

          <div className="mt-8 flex flex-wrap items-center justify-center gap-4">
            <Link
              to="/studio"
              className="inline-flex items-center gap-2 rounded-xl bg-gradient-to-r from-violet-600 to-blue-600 px-6 py-3 text-sm font-semibold text-white shadow-md shadow-violet-500/20 transition hover:brightness-110"
            >
              Start Transliteration
              <ArrowRight className="h-4 w-4" />
            </Link>
            <Link
              to="/model"
              className="inline-flex items-center gap-2 rounded-xl border border-slate-300 bg-white px-6 py-3 text-sm font-semibold text-slate-700 transition hover:bg-slate-50 dark:border-slate-700 dark:bg-slate-900 dark:text-slate-200 dark:hover:bg-slate-800"
            >
              <Cpu className="h-4 w-4" />
              Inspect Architecture
            </Link>
          </div>
        </motion.div>
      </section>

      {/* Features */}
      <section className="mx-auto max-w-6xl px-4 sm:px-6">
        <div className="mb-10 text-center">
          <h2 className="text-2xl font-bold text-slate-900 sm:text-3xl dark:text-white">
            Production-Grade AI Engineering
          </h2>
          <p className="mt-2 text-sm text-slate-600 dark:text-slate-400">
            Designed around clean separation between Colab GPU training and FastAPI inference.
          </p>
        </div>
        <div className="grid grid-cols-1 gap-5 sm:grid-cols-2 lg:grid-cols-4">
          {FEATURES.map((feat) => {
            const Icon = feat.icon;
            return (
              <div key={feat.title} className="surface-card p-6 transition hover:shadow-md">
                <div className="mb-4 flex h-10 w-10 items-center justify-center rounded-xl bg-gradient-to-br from-violet-100 to-blue-100 text-violet-700 dark:from-violet-950 dark:to-blue-950 dark:text-violet-300">
                  <Icon className="h-5 w-5" />
                </div>
                <h3 className="text-sm font-bold text-slate-900 dark:text-white">
                  {feat.title}
                </h3>
                <p className="mt-2 text-sm leading-relaxed text-slate-600 dark:text-slate-400">
                  {feat.desc}
                </p>
              </div>
            );
          })}
        </div>
      </section>

      {/* How it works */}
      <section className="mx-auto max-w-6xl px-4 sm:px-6">
        <div className="surface-card p-8">
          <div className="mb-8 text-center">
            <h2 className="text-2xl font-bold text-slate-900 dark:text-white">
              How TranslitAI Works
            </h2>
          </div>
          <div className="grid grid-cols-1 gap-6 md:grid-cols-3">
            {PIPELINE_STEPS.map((item) => (
              <div
                key={item.step}
                className="rounded-xl border border-slate-200/80 bg-slate-50/70 p-5 dark:border-slate-800 dark:bg-slate-950/50"
              >
                <span className="font-mono text-xs font-bold text-violet-600 dark:text-violet-400">
                  STEP {item.step}
                </span>
                <h3 className="mt-2 text-base font-bold text-slate-900 dark:text-white">
                  {item.title}
                </h3>
                <p className="mt-2 text-sm leading-relaxed text-slate-600 dark:text-slate-400">
                  {item.desc}
                </p>
              </div>
            ))}
          </div>
        </div>
      </section>

      {/* Languages preview */}
      <section className="mx-auto max-w-6xl px-4 sm:px-6">
        <div className="mb-6 flex flex-col items-start justify-between gap-3 sm:flex-row sm:items-end">
          <div>
            <h2 className="flex items-center gap-2 text-2xl font-bold text-slate-900 dark:text-white">
              <Globe2 className="h-6 w-6 text-violet-600 dark:text-violet-400" />
              Multilingual Roadmap
            </h2>
            <p className="mt-1 text-sm text-slate-600 dark:text-slate-400">
              Languages are marked operational only after a trained model is integrated.
            </p>
          </div>
          <Link
            to="/languages"
            className="text-sm font-semibold text-violet-600 hover:underline dark:text-violet-400"
          >
            View all languages →
          </Link>
        </div>
        <div className="grid grid-cols-2 gap-3 sm:grid-cols-3 md:grid-cols-5">
          {PLANNED_LANGS.map((lang) => {
            const operational = Boolean(
              health?.operational_languages.includes(lang.code)
            );
            return (
              <div
                key={lang.code}
                className="surface-card flex flex-col justify-between p-4"
              >
                <div>
                  <p className="text-xl font-bold text-slate-900 dark:text-white font-tamil">
                    {lang.native}
                  </p>
                  <p className="text-xs font-medium text-slate-500">{lang.name}</p>
                </div>
                <div className="mt-3">
                  <StatusBadge
                    status={
                      operational
                        ? "operational"
                        : lang.code === "ta"
                          ? "awaiting_model"
                          : "coming_soon"
                    }
                    label={
                      operational
                        ? "Live"
                        : lang.code === "ta"
                          ? "Awaiting Model"
                          : "Planned"
                    }
                  />
                </div>
              </div>
            );
          })}
        </div>
      </section>
    </div>
  );
}
