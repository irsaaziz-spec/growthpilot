// Number formatting shared by every panel. Negative numbers use a true minus sign.

const minus = (s: string) => s.replace(/^-/, "−");

export const num = (x: number, digits = 1): string =>
  minus(x.toLocaleString("en-US", { minimumFractionDigits: digits, maximumFractionDigits: digits }));

export const signed = (x: number, digits = 1): string => (x > 0 ? "+" : "") + num(x, digits);

export const pct = (x: number, digits = 1): string => `${num(x * 100, digits)}%`;

export const pp = (x: number, digits = 1): string => `${signed(x * 100, digits)} pp`;

export const usd = (x: number, digits = 0): string =>
  (x < 0 ? "−" : "") + "$" + Math.abs(x).toLocaleString("en-US", {
    minimumFractionDigits: digits,
    maximumFractionDigits: digits,
  });

export const signedUsd = (x: number, digits = 0): string => (x > 0 ? "+" : "") + usd(x, digits);

export const compact = (x: number): string =>
  x >= 1000 ? `${num(x / 1000, x % 1000 === 0 || x >= 10_000 ? 0 : 1)}K` : num(x, 0);

export const pValue = (p: number): string => (p < 0.001 ? "p < 0.001" : `p = ${p.toFixed(3)}`);

export const ARM_LABEL: Record<string, string> = {
  control: "No e-mail",
  no_email: "No e-mail",
  mens_email: "Men's e-mail",
  womens_email: "Women's e-mail",
};

export const FEATURE_LABEL: Record<string, string> = {
  recency: "Months since last purchase",
  history: "12-month spend",
  mens: "Buys men's",
  womens: "Buys women's",
  newbie: "New customer",
  zip_rural: "Rural",
  zip_urban: "Urban",
  channel_phone: "Phone channel",
  channel_web: "Web channel",
};

export const SEGMENT_VALUE_LABEL: Record<string, string> = {
  mens_only: "Bought men's only",
  womens_only: "Bought women's only",
  both: "Bought both lines",
  "0": "No",
  "1": "Yes",
  Surburban: "Suburban",
};
