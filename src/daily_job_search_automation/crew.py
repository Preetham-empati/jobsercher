import os

from crewai import LLM
from crewai import Agent, Crew, Process, Task
from crewai.project import CrewBase, agent, crew, task
from crewai_tools import (
	SerperDevTool,
	ScrapeWebsiteTool
)






@CrewBase
class DailyJobSearchAutomationCrew:
    """DailyJobSearchAutomation crew"""

    
    @agent
    def job_search_specialist(self) -> Agent:
        
        
        return Agent(
            config=self.agents_config["job_search_specialist"],
            
            
            tools=[				SerperDevTool(),
				ScrapeWebsiteTool()],
            reasoning=False,
            max_reasoning_attempts=None,
            inject_date=True,
            allow_delegation=False,
            max_iter=25,
            max_rpm=None,
            
            
            max_execution_time=None,
            llm=LLM(
                model="openai/gpt-4o-mini",
                
                
            ),
            
        )
        
    
    @agent
    def email_communication_manager(self) -> Agent:
        
        
        return Agent(
            config=self.agents_config["email_communication_manager"],
            
            
            tools=[],
            reasoning=False,
            max_reasoning_attempts=None,
            inject_date=True,
            allow_delegation=False,
            max_iter=25,
            max_rpm=None,
            
            apps=[
                    "google_gmail/send_email",
                    ],
            
            
            max_execution_time=None,
            llm=LLM(
                model="openai/gpt-4o-mini",
                
                
            ),
            
        )
        
    

    
    @task
    def search_job_opportunities(self) -> Task:
        return Task(
            config=self.tasks_config["search_job_opportunities"],
            markdown=False,
            
            
        )
    
    @task
    def send_daily_job_alert_email(self) -> Task:
        return Task(
            config=self.tasks_config["send_daily_job_alert_email"],
            markdown=False,
            
            
        )
    

    @crew
    def crew(self) -> Crew:
        """Creates the DailyJobSearchAutomation crew"""

        return Crew(
            agents=self.agents,  # Automatically created by the @agent decorator
            tasks=self.tasks,  # Automatically created by the @task decorator
            process=Process.sequential,
            verbose=True,

            chat_llm=LLM(model="openai/gpt-4o-mini"),
        )


