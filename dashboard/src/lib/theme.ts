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
  const [pref, setPref] = useState<ThemePref>(
    () => (localStorage.getItem("gp-theme") as ThemePref | null) ?? "system",
  );
  const [mode, setMode] = useState<Mode>(() => resolve(pref));

  useEffect(() => {
    const apply = () => {
      const next = resolve(pref);
      setMode(next);
      document.documentElement.dataset.theme = next;
    };
    apply();
    localStorage.setItem("gp-theme", pref);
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
