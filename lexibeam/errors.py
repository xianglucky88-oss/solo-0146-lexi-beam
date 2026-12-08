class DeadFrontier(ValueError):
    def __init__(self, position):
        self.position = position
        super().__init__(f'no legal path consumes frame {position}')


class Incomplete(ValueError):
    pass
