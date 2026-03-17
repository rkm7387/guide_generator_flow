from crewai import Agent, Crew, Process, Task
from crewai.project import CrewBase, agent, crew, task
from crewai.agents.agent_builder.base_agent import BaseAgent
from crewai_tools import (
    YoutubeChannelSearchTool,
    YoutubeVideoSearchTool,
    ScrapeWebsiteTool,
    SeleniumScrapingTool,
    ArxivPaperTool,
    FileReadTool,
    PDFSearchTool,
    TXTSearchTool,
    MDXSearchTool
)
from typing import List

# Define the tools
# Youtube agent tools
yt_video_search_tool = YoutubeVideoSearchTool()
yt_channel_search_tool = YoutubeChannelSearchTool()

# web scrapping tool
web_scraping_tool = ScrapeWebsiteTool()
selenium_scapping_tool = SeleniumScrapingTool()

# arxiv research paper tool
arxiv_tool = ArxivPaperTool(download_pdfs=True, use_title_as_filename=True)

# document related tools
file_reader_tool = FileReadTool()
pdf_search_tool = PDFSearchTool()
text_search_tool = TXTSearchTool()
md_search_tool = MDXSearchTool()


@CrewBase
class ResearchCrew():
    """ResearchCrew crew"""

    agents: list[BaseAgent]
    tasks: list[Task]

    # Define path for the config related files
    agents_config = "config/agents.yaml"
    tasks_config = "config/tasks.yaml"

    #======================== AGENTS =========================

    # define agents
    @agent
    def research_manager(self) -> Agent:
        return Agent(
            config = self.agents_config["research_manager"]
        )
    @agent
    def youtube_specialist(self) -> Agent:
        return Agent(
            config = self.agents_config["youtube_specialist"],
            tools=[yt_video_search_tool, yt_channel_search_tool]
        )
    @agent
    def web_specialist(self) -> Agent:
        return Agent(
            config = self.agents_config["web_specialist"],
            tools=[web_scraping_tool,selenium_scapping_tool]
        )
    @agent
    def arxiv_specialist(self) -> Agent:
        return Agent(
            config = self.agents_config["arxiv_specialist"],
            tools=[arxiv_tool]
        )
    @agent
    def document_specialist(self) -> Agent:
        return Agent(
            config = self.agents_config["document_specialist"],
            tools=[file_reader_tool,pdf_search_tool,text_search_tool,md_search_tool]
        )
    
    ####################### TASK ############################

    # define the task
    @task
    def research_compilation(self) ->Task:
        return Task(
            config = self.tasks_config["research_compilation"]
        )
    
    ###################### CREW ##############################

    # define crew
    @crew
    def crew(self) -> Crew:
        return Crew(
            agents=[self.youtube_specialist(),
                    self.arxiv_specialist(),
                    self.web_specialist(),
                    self.document_specialist(),
                    ],
            tasks = [self.research_compilation()],
            verbose=True,
            process=Process.hierarchical,
            planning=True,
            manager_agent=self.research_manager()
        )
   