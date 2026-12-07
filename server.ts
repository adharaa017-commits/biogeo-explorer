import 'dotenv/config';
import { GoogleGenAI, ThinkingLevel } from '@google/genai';
import express, { type Request, type Response } from 'express';
import fs from 'fs';
import path from 'path';
import { fileURLToPath } from 'url';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

const PORT = Number(process.env.PORT) || 3000;
const isProduction = process.env.NODE_ENV === 'production';

interface ChatHistoryItem {
  role: 'user' | 'model';
  text: string;
}

function getGeminiClient(): GoogleGenAI {
  const apiKey = process.env.GEMINI_API_KEY?.trim();
  if (!apiKey || apiKey === 'MY_GEMINI_API_KEY') {
    throw new Error('MISSING_API_KEY');
  }
  return new GoogleGenAI({
    apiKey,
    httpOptions: {
      headers: {
        'User-Agent': 'aistudio-build',
      },
    },
  });
}

async function startServer() {
  const app = express();
  app.use(express.json({ limit: '1mb' }));

  app.post('/api/tanya-ai', async (req: Request, res: Response) => {
    try {
      const body = req.body as {
        message?: unknown;
        contextLabel?: unknown;
        history?: unknown;
      };

      const message = typeof body?.message === 'string' ? body.message.trim() : '';
      if (!message) {
        res.status(400).json({ error: 'Pertanyaan tidak boleh kosong.' });
        return;
      }
      if (message.length > 2000) {
        res.status(400).json({ error: 'Pertanyaan maksimal 2.000 karakter.' });
        return;
      }

      const contextLabel =
        typeof body?.contextLabel === 'string' && body.contextLabel.trim()
          ? body.contextLabel.trim().slice(0, 120)
          : 'Beranda BioGeo Explorer';

      const rawHistory = Array.isArray(body?.history) ? body.history : [];
      const history: ChatHistoryItem[] = rawHistory
        .filter(
          (item): item is ChatHistoryItem =>
            Boolean(item) &&
            typeof item === 'object' &&
            ((item as ChatHistoryItem).role === 'user' ||
              (item as ChatHistoryItem).role === 'model') &&
            typeof (item as ChatHistoryItem).text === 'string' &&
            (item as ChatHistoryItem).text.trim().length > 0
        )
        .slice(-8)
        .map((item) => ({
          role: item.role,
          text: item.text.trim().slice(0, 2000),
        }));

      const ai = getGeminiClient();

      const contents = [
        ...history.map((h) => ({
          role: h.role,
          parts: [{ text: h.text }],
        })),
        {
          role: 'user',
          parts: [{ text: message }],
        },
      ];

      const systemInstruction = [
        'Kamu adalah Asisten Belajar Geografi pada platform BioGeo Explorer untuk murid SMA/MA Kelas XI.',
        'Fokus utamamu adalah materi Keanekaragaman Hayati Flora dan Fauna Indonesia dan Dunia: tingkat keanekaragaman (gen, jenis, ekosistem), faktor persebaran (klimatik, edafik, fisiografis/topografi, biotik), zonasi ketinggian Junghuhn, pembagian biogeografi Indonesia (Asiatis/Paparan Sunda, Peralihan/Wallacea, Australis/Paparan Sahul, Garis Wallace & Weber), 6 region zoogeografi dunia (Oriental, Australian, Ethiopian, Neotropik, Nearktik, Palearktik), 6 bioma daratan utama dunia, serta upaya konservasi In-Situ dan Ex-Situ.',
        `Murid saat ini sedang membuka bagian: "${contextLabel}".`,
        'Berikan jawaban dalam Bahasa Indonesia yang jelas, ramah, akurat secara ilmiah geografi, ringkas (maksimal 2-4 paragraf pendek atau poin-poin rapi), dan sertakan contoh flora/fauna nyata di Indonesia atau dunia bila relevan.',
        'Jika murid bertanya di luar geografi/biogeografi, arahkan dengan sopan kembali ke topik Keanekaragaman Hayati Flora dan Fauna.',
      ].join('\n');

      const sleep = (ms: number) => new Promise((resolve) => setTimeout(resolve, ms));
      const candidateAttempts: { model: string; useThinking: boolean }[] = [
        { model: 'gemini-4-hydrogen', useThinking: true },
        { model: 'gemini-4-hydrogen', useThinking: true },
        { model: 'gemini-3.1-flash-lite', useThinking: false },
      ];

      let responseText: string | undefined;
      let lastError: unknown = null;

      for (let i = 0; i < candidateAttempts.length; i++) {
        const attempt = candidateAttempts[i];
        try {
          const response = await ai.models.generateContent({
            model: attempt.model,
            contents,
            config: {
              systemInstruction,
              ...(attempt.useThinking
                ? { thinkingConfig: { thinkingLevel: ThinkingLevel.LOW } }
                : {}),
            },
          });
          responseText = response.text?.trim();
          if (responseText) break;
        } catch (err: unknown) {
          lastError = err;
          const msg = err instanceof Error ? err.message : String(err);
          const isTransient =
            msg.includes('503') ||
            msg.includes('UNAVAILABLE') ||
            msg.includes('high demand') ||
            msg.includes('DEADLINE_EXCEEDED');

          if (!isTransient || i === candidateAttempts.length - 1) {
            throw err;
          }
          await sleep(700 * (i + 1));
        }
      }

      if (!responseText) {
        if (lastError) throw lastError;
        res.status(502).json({
          error: 'Asisten AI tidak mengembalikan jawaban. Silakan coba tanyakan ulang.',
        });
        return;
      }

      res.json({ reply: responseText });
    } catch (error: unknown) {
      const errMsg = error instanceof Error ? error.message : String(error);

      if (errMsg === 'MISSING_API_KEY') {
        res.status(503).json({
          error:
            'Kunci API Gemini belum dikonfigurasi. Silakan periksa GEMINI_API_KEY pada panel Settings > Secrets.',
        });
        return;
      }

      if (
        errMsg.includes('PERMISSION_DENIED') ||
        errMsg.includes('API_KEY_INVALID') ||
        errMsg.includes('403')
      ) {
        res.status(403).json({
          error:
            'Akses API ditolak atau kunci API tidak valid. Silakan periksa pengaturan GEMINI_API_KEY di panel Settings > Secrets.',
        });
        return;
      }

      if (errMsg.includes('RESOURCE_EXHAUSTED') || errMsg.includes('429')) {
        res.status(429).json({
          error: 'Batas permintaan tercapai sementara. Tunggu beberapa saat lalu coba lagi.',
        });
        return;
      }

      if (
        errMsg.includes('503') ||
        errMsg.includes('UNAVAILABLE') ||
        errMsg.includes('high demand')
      ) {
        res.status(503).json({
          error:
            'Server Gemini AI sedang mengalami lonjakan permintaan sementara (503). Silakan tekan "Coba Lagi" dalam beberapa detik.',
        });
        return;
      }

      console.error('Tanya AI server error:', error);
      res.status(500).json({
        error: 'Terjadi kendala saat menghubungi asisten AI. Silakan coba beberapa saat lagi.',
      });
    }
  });

  if (!isProduction) {
    const { createServer: createViteServer } = await import('vite');
    const vite = await createViteServer({
      server: { middlewareMode: true },
      appType: 'spa',
    });
    app.use(vite.middlewares);
  } else {
    const distDir = path.resolve(__dirname, 'dist');
    app.use(express.static(distDir));
    app.get('*', (_req: Request, res: Response) => {
      const indexHtml = path.join(distDir, 'index.html');
      if (fs.existsSync(indexHtml)) {
        res.sendFile(indexHtml);
      } else {
        res.status(404).send('Build output not found.');
      }
    });
  }

  app.listen(PORT, '0.0.0.0', () => {
    console.log(`BioGeo Explorer server running on http://0.0.0.0:${PORT}`);
  });
}

startServer().catch((err) => {
  console.error('Failed to start BioGeo Explorer server:', err);
  process.exit(1);
});
