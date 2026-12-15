import { useEffect, useState } from "react";

export type ThemePref = "system" | "light" | "dark";
export type Mode = "light" | "dark";

/** Chart colours per mode. Categorical slots are used in this fixed order. */
export const PALETTE = {
  light: {
    series: ["#257de0", "#f47230", "#00b894", "#f2a600"],
    ink: "#191919",
    ink2: "#666666",
    grid: "#e7e7e7",
    axis: "#c2c2c2",
    surface: "#ffffff",
    wash: 0.1,
  },
  dark: {
    series: ["#338ced", "#e76624", "#00a888", "#d28e05"],
    ink: "#efefef",
    ink2: "#9c9c9c",
    grid: "#303030",
    axis: "#474747",
    surface: "#191919",
    wash: 0.16,
  },
} as const;

export type Palette = (typeof PALETTE)[Mode];

const query = () => window.matchMedia("(prefers-color-scheme: dark)");

// Storage can be missing or throw (private mode, sandboxed frames): never let it break the page.
function loadPref(): ThemePref {
  try {
    const saved = localStorage.getItem("gp-theme");
    return saved === "light" || saved === "dark" ? saved : "system";
  } catch {
    return "system";
  }
}

function savePref(pref: ThemePref): void {
  try {
    localStorage.setItem("gp-theme", pref);
  } catch {
    /* the preference is simply not remembered */
  }
}

function resolve(pref: ThemePref): Mode {
  if (pref === "system") return query().matches ? "dark" : "light";
  return pref;
}

export function useTheme(): {
  pref: ThemePref;
  mode: Mode;
  palette: Palette;
  cycle: () => void;
} {
  const [pref, setPref] = useState<ThemePref>(loadPref);
  const [mode, setMode] = useState<Mode>(() => resolve(pref));

  useEffect(() => {
    const apply = () => {
      const next = resolve(pref);
      setMode(next);
      document.documentElement.dataset.theme = next;
    };
    apply();
    savePref(pref);
    const mq = query();
    mq.addEventListener("change", apply);
    return () => mq.removeEventListener("change", apply);
  }, [pref]);

  const order: ThemePref[] = ["system", "light", "dark"];
  return {
    pref,
    mode,
    palette: PALETTE[mode],
    cycle: () => setPref(order[(order.indexOf(pref) + 1) % order.length]),
  };
}
