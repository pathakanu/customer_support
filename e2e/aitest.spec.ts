import { expect, test } from '@playwright/test';

type SupportResponse = {
  category: string;
  sentiment: 'Positive' | 'Neutral' | 'Negative';
  response: string;
};

const scenarios = [
  {
    title: 'categorizes password reset question as technical',
    query: 'How do I reset my password? I keep seeing an error when I try to log in.',
    expectedCategory: 'Technical',
    expectedSentiment: 'Neutral' as const,
  },
  {
    title: 'detects negative sentiment for crashing app complaint',
    query: 'I am furious that your app keeps crashing on startup. This needs to be fixed now.',
    expectedCategory: 'Technical',
    expectedSentiment: 'Negative' as const,
  },
  {
    title: 'categorizes invoice concern as billing',
    query: 'Can you review why I was billed twice this month on my invoice?',
    expectedCategory: 'Billing',
    expectedSentiment: 'Neutral' as const,
  },
  {
    title: 'marks appreciative message as general positive feedback',
    query: 'Just wanted to say thank you for the amazing support experience!',
    expectedCategory: 'General',
    expectedSentiment: 'Positive' as const,
  },
] as const;

scenarios.forEach(({ title, query, expectedCategory, expectedSentiment }) => {
  test(title, async ({ request }) => {
    const response = await request.post('/support', { data: { query } });
    expect(response.ok()).toBeTruthy();

    const payload = (await response.json()) as SupportResponse;

    expect(payload.category.toLowerCase()).toContain(expectedCategory.toLowerCase());
    expect(payload.sentiment).toBe(expectedSentiment);
    expect(payload.response.trim().length).toBeGreaterThan(0);

    if (expectedSentiment === 'Negative') {
      expect(payload.response).toContain('escalated');
    }
  });
});
