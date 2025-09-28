import asyncio
from crawl4ai import AsyncWebCrawler, BrowserConfig, CrawlerRunConfig, DefaultMarkdownGenerator, PruningContentFilter
from loguru import logger

async def crawl_tool(url: str, retries: int = 3, wait_time: int = 60000):
    browser_conf = BrowserConfig(headless=True)
    run_config = CrawlerRunConfig(
        markdown_generator=DefaultMarkdownGenerator(
            content_filter=PruningContentFilter(
                threshold=0.5,
                threshold_type="fixed"
            ),
            options={
                "ignore_links": True,
                "ignore_images": True
            }
        )
    )

    for attempt in range(1, retries + 1):
        try:
            async with AsyncWebCrawler(config=browser_conf) as crawler:
                result = await crawler.arun(
                    url,
                    config=run_config,
                    wait_for="networkidle",   # 等待网络稳定
                    wait_time=wait_time       # 额外等待 ms，避免导航中断
                )
                if result.success:
                    return result.markdown.fit_markdown
                else:
                    logger.warning(f"Crawl failed on attempt {attempt}: {result.error_message}")
        except Exception as e:
            await asyncio.sleep(2)

    logger.warning(f"Failed to crawl {url} after {retries} retries")
    return ""


if __name__ == "__main__":
    url = "http://111.229.73.81/look/Looklist?Id=11829"
    result = asyncio.run(crawl_tool(url))
    print(result)
