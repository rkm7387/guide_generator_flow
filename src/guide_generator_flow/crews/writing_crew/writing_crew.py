from crewai import Agent, Crew, Process, Task
from crewai.project import CrewBase, agent, crew, task
from crewai.agents.agent_builder.base_agent import BaseAgent
from typing import List


@CrewBase
class WritingCrew():
    """WritingCrew crew"""

    agents: list[BaseAgent]
    tasks: list[Task]

    # define the path of config files
    agents_config = "config/agents.yaml"
    tasks_config = "config/tasks.yaml"

    # define agents
    @agent
    def technical_writter(self) -> Agent:
        return Agent(
            config=self.agents_config["technical_writter"]
        )
    
    @agent
    def content_editor(self) -> Agent:
        return Agent(
            config=self.agents_config["content_editor"]
        )
    
    # define task
    @task
    def write_getting_started_guide(self) -> Task:
        return Task(
            config=self.tasks_config["write_getting_started_guide"]
        )
    @task
    def review_and_polish_guide(self) -> Task:
        return Task(
            config=self.tasks_config["review_and_polish_guide"]
        )
    

    # define crew
    @crew
    def crew(self) -> Crew:
        """Creates teh Writing Crew"""
        return Crew(
            agents=self.agents,
            tasks= self.tasks,
            process=Process.sequential,
            verbose=True
        )
