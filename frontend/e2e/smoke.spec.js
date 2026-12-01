import { test, expect } from "@playwright/test";
import path from "node:path";
import fs from "node:fs";
import os from "node:os";

test("OffScript E2E smoke: register, upload, process, search, ask, see citations", async ({ page }) => {
  const unique = Date.now();
  const email = `smoke_${unique}@example.com`;
  const username = `smoke_${unique}`;
  const password = "SmokeTestPassword123!";

  // 1. Register & Login
  await page.goto("/");
  await page.getByRole("tab", { name: /register/i }).click();
  await page.getByLabel(/email address/i).fill(email);
  await page.getByLabel(/username/i).fill(username);
  await page.getByLabel(/^password/i).fill(password);
  await page.getByLabel(/confirm password/i).fill(password);
  await page.getByRole("button", { name: /create account/i }).click();

  // Wait for Documents workspace
  await expect(page.getByText(/document workspace/i)).toBeVisible({ timeout: 15_000 });

  // 2. Upload a sample document
  const tmpFile = path.join(os.tmpdir(), `smoke_notes_${unique}.txt`);
  fs.writeFileSync(
    tmpFile,
    "Q1. What is Remote Procedure Call (RPC)?\nRPC allows a program to call a procedure on a remote server as if it were local. In our test, add(10, 20) returns 30.\n",
    "utf-8",
  );

  const fileInput = page.locator('input[type="file"]');
  await fileInput.setInputFiles(tmpFile);
  await expect(page.getByText(`smoke_notes_${unique}.txt`)).toBeVisible({ timeout: 15_000 });

  // 3. Process & wait for completion ("Indexed" status pill)
  const processBtn = page.getByRole("button", { name: /^process$/i }).first();
  if (await processBtn.isVisible()) {
    await processBtn.click();
  }
  await expect(page.locator(".status-pill.status-completed").first()).toHaveText(/indexed/i, { timeout: 30_000 });

  // 4. Hybrid Search
  await page.getByRole("button", { name: /search/i }).first().click();
  await page.getByPlaceholder(/ask a question or search/i).fill("Remote Procedure Call add 10 20");
  await page.getByRole("button", { name: /^search$/i }).last().click();
  await expect(page.getByText(/smoke_notes_/i).first()).toBeVisible({ timeout: 15_000 });

  // 5. AI Assistant & Citations
  await page.getByRole("button", { name: /ai assistant|assistant/i }).first().click();
  await page.getByPlaceholder(/ask anything|ask a question/i).fill("What does add(10, 20) return in RPC?");
  await page.getByRole("button", { name: /^send$/i }).click();

  await expect(page.getByText(/cited sources/i)).toBeVisible({ timeout: 25_000 });
  await expect(page.locator(".citation-pill-badge").first()).toBeVisible();

  fs.unlinkSync(tmpFile);
});
